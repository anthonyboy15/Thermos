"""Ingesta paralela local (2021-2026) y Auditoría Fase 1 en CPU ($0 Colab)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from thermos.data_contract.collectors_derivs import DerivativesCollector, utc_ms
from thermos.data_contract.pit_store import PITStore, pit_asof_join
from thermos.features.derivatives_flush import compute_causal_derivatives_features
from thermos.validation.backtest_sim import run_candidate_backtest
from thermos.validation.stats_audit import append_trial_ledger, compute_deflated_sharpe_ratio

DATA_ROOT = Path("data")
LEDGER_PATH = Path("artifacts/trials_ledger.jsonl")
SYMBOLS_UM = ["ETHUSDT", "BTCUSDT"]
START_YM = "2021-01"
END_YM = "2026-11"


def _iter_months(start_ym: str, end_ym: str) -> list[str]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out, y, m = [], sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def _iter_days(start_d: date, end_d: date) -> list[str]:
    out, cur = [], start_d
    while cur <= end_d:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def build_or_load_dataset() -> pl.DataFrame:
    store = PITStore(DATA_ROOT)
    final_rel = "processed/s1_pit_2021_2026.parquet"
    if (DATA_ROOT / final_rel).exists():
        print(f"[CACHE] Cargando dataset existente: {DATA_ROOT / final_rel}")
        return store.read_parquet(final_rel)

    months = _iter_months(START_YM, END_YM)
    days = _iter_days(date(2021, 1, 1), date(2026, 11, 30))

    # 1. Descarga paralela Binance Vision mensual (klines, funding 8h, USDCUSDT)
    if (DATA_ROOT / "raw/binance_um_klines_2021_2026.parquet").exists():
        df_klines = store.read_parquet("raw/binance_um_klines_2021_2026.parquet")
        df_funding_cex = store.read_parquet("raw/binance_um_funding_2021_2026.parquet")
        df_usdc = store.read_parquet("raw/binance_spot_usdcusdt_2021_2026.parquet")
    else:
        print(f"[1/4] Descargando {len(months)} meses de Binance Vision (klines, funding, USDC)...")

        def _fetch_month(ym: str):
            c = DerivativesCollector(timeout=25.0)
            kl, fn, us = [], [], []
            try:
                for sym in SYMBOLS_UM:
                    try:
                        kl.extend([r.model_dump() for r in c.fetch_binance_um_klines_month(sym, "1h", ym)])
                        fn.extend([r.model_dump() for r in c.fetch_binance_funding_month(sym, ym)])
                    except Exception:
                        pass
                try:
                    us.extend([r.model_dump() for r in c.fetch_binance_spot_klines_month("USDCUSDT", "1h", ym)])
                except Exception:
                    pass
            finally:
                c.close()
            return kl, fn, us

        all_kl, all_fn, all_us = [], [], []
        with ThreadPoolExecutor(max_workers=12) as ex:
            for kl, fn, us in ex.map(_fetch_month, months):
                all_kl.extend(kl)
                all_fn.extend(fn)
                all_us.extend(us)
        df_klines = pl.DataFrame(all_kl)
        df_funding_cex = pl.DataFrame(all_fn)
        df_usdc = pl.DataFrame(all_us)
        store.write_parquet(df_klines, "raw/binance_um_klines_2021_2026.parquet")
        store.write_parquet(df_funding_cex, "raw/binance_um_funding_2021_2026.parquet")
        store.write_parquet(df_usdc, "raw/binance_spot_usdcusdt_2021_2026.parquet")
        print(f"      Klines={df_klines.shape}, FundingCEX={df_funding_cex.shape}, USDC={df_usdc.shape}")

    # 2. Descarga paralela Binance Vision metrics 5m (guardando 1 fila por hora causal para velocidad/RAM)
    if (DATA_ROOT / "raw/binance_um_metrics_2021_2026.parquet").exists():
        df_metrics = store.read_parquet("raw/binance_um_metrics_2021_2026.parquet")
    else:
        print(f"[2/4] Descargando {len(days)} días de Binance Vision metrics 5m en paralelo (20 hilos)...")

        def _fetch_day(d_str: str):
            c = DerivativesCollector(timeout=20.0)
            out = []
            try:
                for sym in SYMBOLS_UM:
                    try:
                        pts = c.fetch_binance_metrics_day(sym, d_str)
                        # Conservar muestras cada 15m/60m (mantiene exactitud 1h con 4x menos RAM)
                        out.extend([r.model_dump() for r in pts[::3]])
                    except Exception:
                        pass
            finally:
                c.close()
            return out

        all_m = []
        done = 0
        with ThreadPoolExecutor(max_workers=20) as ex:
            futs = [ex.submit(_fetch_day, d) for d in days]
            for f in as_completed(futs):
                all_m.extend(f.result())
                done += 1
                if done % 500 == 0:
                    print(f"      Progreso metrics: {done}/{len(days)} días ({len(all_m)} filas)")
        df_metrics = pl.DataFrame(all_m)
        store.write_parquet(df_metrics, "raw/binance_um_metrics_2021_2026.parquet")
        print(f"      Metrics guardadas: {df_metrics.shape}")

    # 3. Hyperliquid funding 1h (2024-2026) y Deribit DVOL 1h (2021-2026)
    if (DATA_ROOT / "raw/hl_funding_dvol_2021_2026.parquet").exists():
        df_hl_funding = store.read_parquet("raw/hl_funding_2024_2026.parquet")
        df_dvol = store.read_parquet("raw/hl_funding_dvol_2021_2026.parquet")
    else:
        print("[3/4] Descargando Hyperliquid funding 1h (2024-2026) y Deribit DVOL 1h (2021-2026)...")
        c = DerivativesCollector(timeout=30.0)
        hl_rows, dvol_rows = [], []
        end_now = int(datetime.now(timezone.utc).timestamp() * 1000)
        try:
            for coin, sym_um in [("ETH", "ETHUSDT"), ("BTC", "BTCUSDT")]:
                for r in c.fetch_hyperliquid_funding_history(coin, utc_ms(2024, 1, 1), end_now):
                    d = r.model_dump()
                    d["symbol"] = sym_um
                    hl_rows.append(d)
                for r in c.fetch_deribit_dvol(coin, utc_ms(2021, 3, 24), end_now):
                    d = r.model_dump()
                    d["symbol"] = sym_um
                    dvol_rows.append(d)
        finally:
            c.close()
        df_hl_funding = pl.DataFrame(hl_rows)
        df_dvol = pl.DataFrame(dvol_rows)
        store.write_parquet(df_hl_funding, "raw/hl_funding_2024_2026.parquet")
        store.write_parquet(df_dvol, "raw/hl_funding_dvol_2021_2026.parquet")
        print(f"      HL 1h funding={df_hl_funding.shape}, Deribit DVOL={df_dvol.shape}")

    # 4. Ensamblado PIT
    print("[4/4] Ensamblando dataset PIT 2021-2026 con aserciones anti-leakage...")
    hl_split_ms = utc_ms(2024, 1, 1)
    df_fund_all = pl.concat(
        [
            df_funding_cex.filter(pl.col("event_ts_ms") < hl_split_ms),
            df_hl_funding.filter(pl.col("event_ts_ms") >= hl_split_ms),
        ],
        how="diagonal_relaxed",
    )
    s1_df = pit_asof_join(df_klines, df_metrics, ["sum_open_interest", "sum_taker_ls_vol_ratio"], by_col="symbol")
    s1_df = pit_asof_join(s1_df, df_fund_all, ["funding_rate", "interval_hours"], by_col="symbol").rename(
        {"interval_hours": "funding_interval_hours"}
    )
    s1_df = pit_asof_join(s1_df, df_dvol.rename({"close": "dvol_close"}), ["dvol_close"], by_col="symbol")
    s1_df = pit_asof_join(s1_df, df_usdc.rename({"close": "usdc_usdt_price"}), ["usdc_usdt_price"], by_col=None)
    path, sha = store.write_parquet(s1_df, final_rel)
    print(f"[OK] Dataset PIT guardado: {path} {s1_df.shape} sha256={sha[:12]}...")
    return s1_df


def _bh_stats(df: pl.DataFrame) -> tuple[float, float, float]:
    c = df.sort("close_ts_ms")["close"].to_numpy()
    if len(c) < 2:
        return 0.0, 0.0, 0.0
    rets = np.diff(c) / c[:-1]
    tot = float(c[-1] / c[0] - 1.0)
    sr = float(np.mean(rets) / np.std(rets, ddof=1) * np.sqrt(8760.0)) if np.std(rets) > 1e-12 else 0.0
    peak = np.maximum.accumulate(c)
    dd = float(np.max((peak - c) / peak))
    return tot, sr, dd


def run_audit(df_all: pl.DataFrame) -> None:
    splits = [
        ("2021-2023 (Incl. Crash 2022)", utc_ms(2021, 4, 1), utc_ms(2024, 1, 1)),
        ("2024-2026 (HL 1h Funding)  ", utc_ms(2024, 1, 1), utc_ms(2026, 12, 1)),
        ("FULL 2021-2026 (5.7 años)  ", utc_ms(2021, 4, 1), utc_ms(2026, 12, 1)),
    ]
    n_trials_total = 4  # M1_LONG, M1_SHORT, M1_BOTH, S1V2_LONG

    for sym in SYMBOLS_UM:
        sz_dec = 4 if "ETH" in sym else 5
        sym_df = compute_causal_derivatives_features(df_all.filter(pl.col("symbol") == sym))
        print(f"\n==================== {sym} ====================")
        for split_name, t0, t1 in splits:
            sub = sym_df.filter((pl.col("close_ts_ms") >= t0) & (pl.col("close_ts_ms") < t1))
            bh_ret, bh_sr, bh_dd = _bh_stats(sub)
            print(f"\n--- {split_name} | B&H: Ret={bh_ret:+.1%} SR={bh_sr:+.2f} MaxDD={bh_dd:.1%} ---")
            configs = [
                ("M1_LONG_20bps", "M1", "LONG_ONLY", 20.0, 0, True),
                ("M1_SHORT_20bps", "M1", "SHORT_ONLY", 20.0, 0, True),
                ("M1_BOTH_20bps", "M1", "BOTH", 20.0, 0, True),
                ("M1_BOTH_40bps_2x", "M1", "BOTH", 40.0, 0, True),
                ("M1_BOTH_LAG1", "M1", "BOTH", 20.0, 1, True),
                ("S1V2_LONG_20bps", "S1V2", "LONG_ONLY", 20.0, 0, False),
                ("S1V2_LONG_40bps", "S1V2", "LONG_ONLY", 40.0, 0, False),
            ]
            for tag, strat, mode, bps, lag, trail in configs:
                res = run_candidate_backtest(
                    sub,
                    strategy=strat,
                    mode=mode,
                    sz_decimals=sz_dec,
                    round_trip_cost_bps=bps,
                    signal_delay_bars=lag,
                    use_trailing_stop=trail,
                )
                dsr = compute_deflated_sharpe_ratio(res.bar_returns, n_trials=n_trials_total)
                tot_ret = (res.final_equity_usd / res.initial_equity_usd) - 1.0
                print(
                    f"  {tag:17s} | tr={res.total_trades:3d} | Win={res.win_rate:4.0%} | "
                    f"Ret={tot_ret:+6.1%} | SR={res.sharpe_annualized:+.2f} | "
                    f"PF={res.profit_factor:4.2f} | DD={res.max_drawdown_pct:5.1%} | DSR={dsr:.3f}"
                )
                if "FULL" in split_name and bps == 20.0 and lag == 0:
                    append_trial_ledger(
                        LEDGER_PATH,
                        {
                            "symbol": sym,
                            "split": split_name.strip(),
                            "tag": tag,
                            "trades": res.total_trades,
                            "ret": tot_ret,
                            "sharpe": res.sharpe_annualized,
                            "pf": res.profit_factor,
                            "max_dd": res.max_drawdown_pct,
                            "dsr": dsr,
                        },
                    )


if __name__ == "__main__":
    df_pit = build_or_load_dataset()
    run_audit(df_pit)
