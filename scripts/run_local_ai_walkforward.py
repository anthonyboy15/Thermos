"""Ingesta de SOLUSDT + Auditoría Purged Walk-Forward OOS (2023-2026) con IA Supervisada en CPU."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from thermos.data_contract.collectors_derivs import DerivativesCollector, utc_ms
from thermos.data_contract.pit_store import PITStore, pit_asof_join
from thermos.features.quant_factors import QUANT_FEATURE_COLS, build_daily_quant_panel
from thermos.validation.stats_audit import append_trial_ledger, compute_deflated_sharpe_ratio

DATA_ROOT = Path("data")
LEDGER_PATH = Path("artifacts/trials_ledger.jsonl")
MULTI_PARQUET = "processed/multi_asset_pit_2021_2026.parquet"
DAILY_PARQUET = "processed/daily_quant_panel_2021_2026.parquet"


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


def load_or_build_multi_asset_panel() -> pl.DataFrame:
    store = PITStore(DATA_ROOT)
    if (DATA_ROOT / MULTI_PARQUET).exists():
        df_all = store.read_parquet(MULTI_PARQUET)
    elif (DATA_ROOT / DAILY_PARQUET).exists():
        return store.read_parquet(DAILY_PARQUET)
    else:
        base_df = store.read_parquet("processed/s1_pit_2021_2026.parquet")
        months = _iter_months("2021-01", "2026-11")
        days = _iter_days(date(2021, 1, 1), date(2026, 11, 30))

        print("[1/3] Descargando SOLUSDT klines 1h + funding 8h (2021-2026)...")

        def _fetch_sol_m(ym: str):
            c = DerivativesCollector(timeout=25.0)
            kl, fn = [], []
            try:
                try:
                    kl = [r.model_dump() for r in c.fetch_binance_um_klines_month("SOLUSDT", "1h", ym)]
                    fn = [r.model_dump() for r in c.fetch_binance_funding_month("SOLUSDT", ym)]
                except Exception:
                    pass
            finally:
                c.close()
            return kl, fn

        sol_kl, sol_fn = [], []
        with ThreadPoolExecutor(max_workers=12) as ex:
            for kl, fn in ex.map(_fetch_sol_m, months):
                sol_kl.extend(kl)
                sol_fn.extend(fn)

        print(f"[2/3] Descargando SOLUSDT metrics 5m ({len(days)} días, 20 hilos)...")

        def _fetch_sol_d(d_str: str):
            c = DerivativesCollector(timeout=20.0)
            try:
                pts = c.fetch_binance_metrics_day("SOLUSDT", d_str)
                return [r.model_dump() for r in pts[::3]]
            except Exception:
                return []
            finally:
                c.close()

        sol_m = []
        with ThreadPoolExecutor(max_workers=20) as ex:
            futs = [ex.submit(_fetch_sol_d, d) for d in days]
            for idx, f in enumerate(as_completed(futs), 1):
                sol_m.extend(f.result())
                if idx % 500 == 0:
                    print(f"      Progreso SOL metrics: {idx}/{len(days)}")

        print("[3/3] Descargando Hyperliquid SOL funding 1h (2024-2026)...")
        c = DerivativesCollector(timeout=30.0)
        end_now = int(datetime.now(timezone.utc).timestamp() * 1000)
        try:
            sol_hl_fn = []
            for r in c.fetch_hyperliquid_funding_history("SOL", utc_ms(2024, 1, 1), end_now):
                d = r.model_dump()
                d["symbol"] = "SOLUSDT"
                sol_hl_fn.append(d)
        finally:
            c.close()

        df_kl = pl.DataFrame(sol_kl)
        df_m = pl.DataFrame(sol_m)
        hl_split = utc_ms(2024, 1, 1)
        df_fn = pl.concat(
            [
                pl.DataFrame(sol_fn).filter(pl.col("event_ts_ms") < hl_split),
                pl.DataFrame(sol_hl_fn).filter(pl.col("event_ts_ms") >= hl_split),
            ],
            how="diagonal_relaxed",
        )
        df_dvol_eth = store.read_parquet("raw/hl_funding_dvol_2021_2026.parquet").filter(pl.col("symbol") == "ETHUSDT")
        df_dvol_sol = df_dvol_eth.with_columns(pl.lit("SOLUSDT").alias("symbol"))
        df_usdc = store.read_parquet("raw/binance_spot_usdcusdt_2021_2026.parquet")

        sol_pit = pit_asof_join(df_kl, df_m, ["sum_open_interest", "sum_taker_ls_vol_ratio"], by_col="symbol")
        sol_pit = pit_asof_join(sol_pit, df_fn, ["funding_rate", "interval_hours"], by_col="symbol").rename(
            {"interval_hours": "funding_interval_hours"}
        )
        sol_pit = pit_asof_join(sol_pit, df_dvol_sol.rename({"close": "dvol_close"}), ["dvol_close"], by_col="symbol")
        sol_pit = pit_asof_join(sol_pit, df_usdc.rename({"close": "usdc_usdt_price"}), ["usdc_usdt_price"], by_col=None)

        df_all = pl.concat([base_df, sol_pit], how="diagonal_relaxed").sort(["symbol", "close_ts_ms"])
        store.write_parquet(df_all, MULTI_PARQUET)

    panel = build_daily_quant_panel(df_all)
    store.write_parquet(panel, DAILY_PARQUET)
    print(f"[OK] Panel diario cuantitativo guardado: {panel.shape}")
    return panel


def _eval_oos_returns(ret_next: np.ndarray, fund_next: np.ndarray, pos: np.ndarray, cost_bps: float) -> tuple[float, float, float, int]:
    turnover = np.abs(np.diff(pos, prepend=0.0))
    net = pos * ret_next - pos * fund_next - turnover * (cost_bps / 2.0 / 10_000.0)
    eq = np.cumprod(1.0 + net)
    peak = np.maximum.accumulate(eq)
    dd = float(np.max((peak - eq) / peak))
    sr = float(np.mean(net) / np.std(net, ddof=1) * np.sqrt(365.0)) if np.std(net) > 1e-12 else 0.0
    n_sw = int(np.sum(turnover > 0.05))
    return float(eq[-1] - 1.0), sr, dd, n_sw


def run_walkforward_ai(panel: pl.DataFrame) -> None:
    # Target causal de entrenamiento: retorno acumulado t+1..t+3 > 0 (suaviza ruido 1d)
    # Ejecución y evaluación estrictas sobre retorno diario t+1 (100% sin solapamiento de retorno)
    df = (
        panel.sort(["symbol", "day_id"])
        .with_columns(
            [
                (pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1.0).alias("ret_next_1d"),
                pl.col("daily_funding").shift(-1).over("symbol").fill_null(0.0).alias("fund_next_1d"),
                (pl.col("close").shift(-3).over("symbol") / pl.col("close") - 1.0).alias("ret_fwd_3d"),
                pl.col("close_ts_ms").cast(pl.Datetime("ms")).dt.year().alias("year"),
            ]
        )
        .drop_nulls(subset=["ret_next_1d", "ret_fwd_3d", "rvol_20d", "dist_sma50"])
    )

    oos_years = [2023, 2024, 2025, 2026]
    purge_days = 7

    for model_name in ["LGBM_VolTgt", "LogReg_L2_VolTgt"]:
        port_rets_20: dict[int, np.ndarray] = {}
        port_rets_40: dict[int, np.ndarray] = {}
        bh_rets: dict[int, np.ndarray] = {}

        print(f"\n==================== {model_name} (Purged Walk-Forward OOS 2023-2026) ====================")
        for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
            sdf = df.filter(pl.col("symbol") == sym).sort("day_id")
            oos_pos_list, oos_ret_list, oos_fund_list, oos_day_list = [], [], [], []

            for yr in oos_years:
                test_df = sdf.filter(pl.col("year") == yr)
                if test_df.height == 0:
                    continue
                first_test_day = int(test_df["day_id"].min())
                train_df = sdf.filter(pl.col("day_id") < (first_test_day - purge_days))
                if train_df.height < 180:
                    continue

                x_tr = np.nan_to_num(train_df.select(QUANT_FEATURE_COLS).fill_null(0.0).to_numpy(), nan=0.0, posinf=0.0, neginf=0.0)
                y_tr = (train_df["ret_fwd_3d"].to_numpy() > 0.004).astype(int)
                x_te = np.nan_to_num(test_df.select(QUANT_FEATURE_COLS).fill_null(0.0).to_numpy(), nan=0.0, posinf=0.0, neginf=0.0)

                if model_name == "LGBM_VolTgt":
                    clf = LGBMClassifier(
                        n_estimators=120,
                        max_depth=3,
                        num_leaves=7,
                        learning_rate=0.04,
                        min_child_samples=40,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_alpha=1.0,
                        reg_lambda=5.0,
                        random_state=42,
                        verbose=-1,
                        n_jobs=4,
                    )
                    clf.fit(x_tr, y_tr)
                    prob = clf.predict_proba(x_te)[:, 1]
                else:
                    scaler = StandardScaler()
                    x_tr_s = scaler.fit_transform(x_tr)
                    x_te_s = scaler.transform(x_te)
                    clf = LogisticRegression(l1_ratio=0.0, C=0.05, max_iter=500, random_state=42)
                    clf.fit(x_tr_s, y_tr)
                    prob = clf.predict_proba(x_te_s)[:, 1]

                # Histéresis sobre probabilidad para eliminar whipsaws (entra >=0.54, sale <=0.46)
                dvol = test_df["dvol_close"].fill_null(60.0).to_numpy()
                vol_w = np.clip(np.round(35.0 / np.maximum(dvol, 25.0), 1), 0.4, 1.0)
                pos = np.zeros(len(prob))
                st = 0.0
                for k, pr in enumerate(prob):
                    if st == 0.0 and pr >= 0.54:
                        st = 1.0
                    elif st == 1.0 and pr <= 0.46:
                        st = 0.0
                    pos[k] = st * vol_w[k]

                oos_pos_list.append(pos)
                oos_ret_list.append(test_df["ret_next_1d"].to_numpy())
                oos_fund_list.append(test_df["fund_next_1d"].to_numpy())
                oos_day_list.append(test_df["day_id"].to_numpy())

            pos_all = np.concatenate(oos_pos_list)
            ret_all = np.concatenate(oos_ret_list)
            fund_all = np.concatenate(oos_fund_list)
            days_all = np.concatenate(oos_day_list)

            r_bh, sr_bh, dd_bh, _ = _eval_oos_returns(ret_all, fund_all, np.ones_like(pos_all), 0.0)
            r_20, sr_20, dd_20, sw_20 = _eval_oos_returns(ret_all, fund_all, pos_all, 20.0)
            r_40, sr_40, dd_40, _ = _eval_oos_returns(ret_all, fund_all, pos_all, 40.0)

            turnover = np.abs(np.diff(pos_all, prepend=0.0))
            net_20 = pos_all * ret_all - pos_all * fund_all - turnover * (20.0 / 2.0 / 10_000.0)
            net_40 = pos_all * ret_all - pos_all * fund_all - turnover * (40.0 / 2.0 / 10_000.0)
            dsr = compute_deflated_sharpe_ratio(net_20, n_trials=8, periods_per_year=365.0)

            for d_id, n20, n40, bhr in zip(days_all, net_20, net_40, ret_all):
                di = int(d_id)
                port_rets_20[di] = port_rets_20.get(di, 0.0) + n20 / 3.0
                port_rets_40[di] = port_rets_40.get(di, 0.0) + n40 / 3.0
                bh_rets[di] = bh_rets.get(di, 0.0) + bhr / 3.0

            print(
                f"  {sym:8s} | B&H: {r_bh:+6.1%} (SR {sr_bh:+.2f}, DD {dd_bh:4.1%}) | "
                f"AI 20bps: {r_20:+6.1%} (SR {sr_20:+.2f}, DD {dd_20:4.1%}, sw={sw_20}, DSR={dsr:.3f}) | "
                f"40bps SR={sr_40:+.2f}"
            )

        sorted_days = sorted(port_rets_20)
        p20 = np.array([port_rets_20[d] for d in sorted_days])
        p40 = np.array([port_rets_40[d] for d in sorted_days])
        pbh = np.array([bh_rets[d] for d in sorted_days])

        def _agg(arr: np.ndarray) -> tuple[float, float, float]:
            eq = np.cumprod(1.0 + arr)
            dd = float(np.max((np.maximum.accumulate(eq) - eq) / np.maximum.accumulate(eq)))
            sr = float(np.mean(arr) / np.std(arr, ddof=1) * np.sqrt(365.0))
            return float(eq[-1] - 1.0), sr, dd

        r_b, sr_b, dd_b = _agg(pbh)
        r_p20, sr_p20, dd_p20 = _agg(p20)
        r_p40, sr_p40, dd_p40 = _agg(p40)
        dsr_p = compute_deflated_sharpe_ratio(p20, n_trials=8, periods_per_year=365.0)
        print(
            f"  >> PORTAFOLIO (BTC+ETH+SOL) | B&H: {r_b:+6.1%} (SR {sr_b:+.2f}, DD {dd_b:4.1%}) | "
            f"AI 20bps: {r_p20:+6.1%} (SR {sr_p20:+.2f}, DD {dd_p20:4.1%}, DSR={dsr_p:.3f}) | "
            f"AI 40bps: {r_p40:+6.1%} (SR {sr_p40:+.2f}, DD {dd_p40:4.1%})"
        )
        append_trial_ledger(
            LEDGER_PATH,
            {
                "symbol": "PORTFOLIO_BTC_ETH_SOL",
                "split": "OOS_2023_2026",
                "tag": model_name,
                "ret_20bps": r_p20,
                "sharpe_20bps": sr_p20,
                "max_dd_20bps": dd_p20,
                "sharpe_40bps": sr_p40,
                "dsr": dsr_p,
            },
        )


if __name__ == "__main__":
    panel = load_or_build_multi_asset_panel()
    run_walkforward_ai(panel)
