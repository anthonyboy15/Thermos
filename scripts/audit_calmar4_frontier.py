"""Auditoría de Frontera Eficiente (CAGR >= 45%, MaxDD <= 10-12%):
Combina S01 (BULL QR-SAC v3 + BEAR estructural) con ejecución horaria SL-first, Trailing SL ATR y DD-Brake.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from thermos.rl.qrsac_v3 import AsymmetricLeverageActor
from thermos.rl.train_qrsac_v2 import build_walkforward_folds, compute_causal_lgbm_priors
from thermos.rl.train_qrsac_v3 import select_meta_features
from thermos.signals.portfolio_fusion import Block1RiskConfig, apply_vol_target_and_dd_brake
from thermos.strategies.regime_orchestrator import compute_bear_specialist_weights_np


def _metrics(eq_curve: np.ndarray, rebs: int, years: float) -> dict[str, Any]:
    r = eq_curve[1:] / np.maximum(eq_curve[:-1], 1e-12) - 1.0
    ratio = max(float(eq_curve[-1] / max(eq_curve[0], 1e-12)), 1e-6)
    cagr = float((ratio ** (1.0 / max(years, 1e-6)) - 1.0) * 100.0)
    pk = np.maximum.accumulate(eq_curve)
    max_dd = float(np.max((pk - eq_curve) / np.maximum(pk, 1e-12)) * 100.0)
    sr = float((np.mean(r) / max(np.std(r), 1e-12)) * np.sqrt(8760.0))
    return {
        "final_eq": round(float(eq_curve[-1]), 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sr, 3),
        "calmar": round(cagr / max(max_dd, 1e-6), 3),
        "rebalances": rebs,
    }


def _load_hourly_ohlc(parquet_path: Path) -> dict[int, dict[str, tuple[float, float, float, float, float]]]:
    """Devuelve {open_ts_ms // 3_600_000: {symbol: (o, h, l, c, fund_1h)}}."""
    df = pl.read_parquet(parquet_path).select(
        ["symbol", "open_ts_ms", "open", "high", "low", "close", "funding_rate", "funding_interval_hours"]
    )
    out: dict[int, dict[str, tuple[float, float, float, float, float]]] = {}
    for sym, ots, o, h, l, c, fr, fih in df.iter_rows():
        if sym not in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
            continue
        hr = int(ots) // 3_600_000
        f1 = float(fr or 0.0) / (1.0 if fih == 1 else 8.0)
        out.setdefault(hr, {})[sym] = (float(o), float(h), float(l), float(c), f1)
    return out


def main() -> None:
    npz = np.load("data/processed/panel_4h_v2_tensors_2021_2026.npz", allow_pickle=True)
    ts_ms = npz["timestamps_ms"]
    fnames = [str(x) for x in npz["feature_names"]]
    idx = {n: i for i, n in enumerate(fnames)}
    rf = npz["features"].astype(np.float32)
    aux6 = npz["aux_ret_6b"].astype(np.float32)
    aux18 = npz["aux_ret_18b"].astype(np.float32)
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

    hourly_map = _load_hourly_ohlc(Path("data/processed/multi_asset_pit_2021_2026.parquet"))
    folds = build_walkforward_folds(ts_ms)
    meta_base = select_meta_features(rf, fnames)
    ckpt_dir = Path("artifacts/qrsac_v3_run1")

    # Precalcular pesos crudos S01 (BULL SHIELD_B + BEAR estructural) cada barra 4h
    w_sig_by_fold = []
    for fold in folds:
        ckpts = sorted(ckpt_dir.glob(f"best_fold{fold.fold_id}_seed*.pt"))
        priors = compute_causal_lgbm_priors(rf, aux6, aux18, train_end_idx=fold.train_end_idx, n_estimators=120)
        fm = np.concatenate([meta_base, priors], axis=-1)
        actors, meds, iqrs = [], [], []
        for p in ckpts:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            act = AsymmetricLeverageActor(n_assets=3, n_features=14, d_model=32, hidden_dim=128)
            act.load_state_dict(ck["actor_state_dict"])
            act.eval()
            actors.append(act)
            meds.append(np.asarray(ck["scaler_median"], np.float32))
            iqrs.append(np.maximum(np.asarray(ck["scaler_iqr"], np.float32), 1e-6))

        t0, t1 = fold.test_start_idx, fold.test_end_idx
        T_f = t1 - t0
        w_raw_seq = np.zeros((T_f, 3), dtype=np.float32)
        rvol_seq = rf[t0:t1, :, idx["rvol_60b"]]
        atr_seq = rf[t0:t1, :, idx["atr_norm_14b"]]
        w_prev = np.zeros(3, np.float32)
        with torch.no_grad():
            for k in range(T_f):
                t = t0 + k
                if k % 6 == 0:
                    pstate = torch.tensor([[w_prev[0], w_prev[1], w_prev[2], abs(w_prev).sum(), w_prev.sum(), 0.0, 0.0, float(rvol_seq[k].mean())]], dtype=torch.float32)
                    preds = [act.act_deterministic(torch.tensor(np.clip((fm[t] - m) / q, -10, 10)).view(1, 1, 3, 14), pstate)[0][0].numpy() for act, m, q in zip(actors, meds, iqrs)]
                    w_bull = np.mean(preds, axis=0)
                    b120, b300 = float(rf[t, 0, idx["btc_dist_sma120"]]), float(rf[t, 0, idx["btc_dist_sma300"]])
                    w_sb = np.where((b120 < 0 and b300 < 0) & (w_bull > 0), 0.0, w_bull)
                    w_br = compute_bear_specialist_weights_np(
                        rf[t, :, idx["dist_sma120"]], rf[t, :, idx["dist_sma300"]],
                        rf[t, :, idx["ret_18b"]], rf[t, :, idx["ret_42b"]],
                        rf[t, :, idx["vwap_dist_6b"]], rf[t, :, idx["rsi_norm_30b"]],
                        rf[t, :, idx["z_funding_180b"]], rf[t, :, idx["obv_roc_20b"]],
                        b120, b300, max_short_weight=0.75,
                    )
                    w_prev = (w_sb + w_br).astype(np.float32)
                w_raw_seq[k] = w_prev
        w_sig_by_fold.append((t0, t1, w_raw_seq, rvol_seq, atr_seq))

    def run_1h_sim(vt: float, sl_pct: float, trail_atr_mult: float, fee_bps_rt: float = 8.0, dd_start: float = 0.04, dd_full: float = 0.10, dd_min: float = 0.25) -> tuple[dict[str, Any], dict[int, float]]:
        cfg = Block1RiskConfig(
            target_ann_vol=vt, vol_scale_min=0.40, vol_scale_max=1.60,
            dd_brake_start=dd_start, dd_brake_full=dd_full, dd_brake_min_scale=dd_min,
        )
        fee_side = (fee_bps_rt / 10_000.0) * 0.5
        eq = 100.0
        pk = 100.0
        eq_curve = [eq]
        yr_start: dict[int, float] = {}
        yr_end: dict[int, float] = {}
        rebs = 0
        # posiciones activas: sym -> (dir, notional_usd, entry_px, sl_px, peak_px)
        pos: dict[str, list[float]] = {}

        for t0, t1, w_raw_seq, rvol_seq, atr_seq in w_sig_by_fold:
            for k in range(t1 - t0):
                t = t0 + k
                bar_close_hr = int(ts_ms[t]) // 3_600_000
                bar_yr = datetime.fromtimestamp(int(ts_ms[t]) / 1000, timezone.utc).year
                yr_start.setdefault(bar_yr, eq)

                # Decision cada 24h (k % 6 == 0)
                if k % 6 == 0:
                    dd = (pk - eq) / max(pk, 1e-9)
                    wt = apply_vol_target_and_dd_brake(
                        torch.tensor(w_raw_seq[k]).view(1, 3),
                        torch.tensor(rvol_seq[k]).view(1, 3),
                        torch.tensor([dd]),
                        cfg,
                    )[0].numpy()
                    # Abrir / ajustar posiciones al inicio de la siguiente hora
                    nxt_hr = hourly_map.get(bar_close_hr + 1, {})
                    for i, sym in enumerate(syms):
                        if sym not in nxt_hr:
                            continue
                        px = nxt_hr[sym][0]
                        target_w = float(wt[i]) if abs(float(wt[i])) >= 0.105 else 0.0
                        cur = pos.get(sym)
                        cur_dir = int(cur[0]) if cur else 0
                        new_dir = 1 if target_w > 0 else (-1 if target_w < 0 else 0)
                        if cur and (new_dir != cur_dir):
                            # Cerrar actual
                            exit_pnl = cur[1] * cur[0] * (px / cur[2] - 1.0) - cur[1] * fee_side
                            eq += exit_pnl
                            pos.pop(sym, None)
                            rebs += 1
                            cur = None
                        if cur is None and new_dir != 0 and eq >= 75.0:
                            notional = abs(target_w) * eq
                            if notional >= 10.50:
                                eq -= notional * fee_side
                                sl_px = px * (1.0 - sl_pct) if new_dir == 1 else px * (1.0 + sl_pct)
                                pos[sym] = [float(new_dir), notional, px, sl_px, px]
                                rebs += 1

                # Simular las 4 horas internas (SL-first + Trailing Stop ATR)
                for h_off in range(1, 5):
                    hr_data = hourly_map.get(bar_close_hr + h_off, {})
                    for sym in list(pos.keys()):
                        if sym not in hr_data:
                            continue
                        o, h, l, c, f1 = hr_data[sym]
                        d, ntl, entry, sl_px, best_px = pos[sym]
                        # Funding horario
                        eq -= d * ntl * f1
                        # Actualizar best_px y trailing SL
                        if d == 1:
                            if h > best_px:
                                best_px = h
                                if trail_atr_mult > 0:
                                    atr_abs = max(float(atr_seq[k, syms.index(sym)]), 0.015) * best_px
                                    sl_px = max(sl_px, best_px - trail_atr_mult * atr_abs)
                            hit_sl = l <= sl_px
                        else:
                            if l < best_px:
                                best_px = l
                                if trail_atr_mult > 0:
                                    atr_abs = max(float(atr_seq[k, syms.index(sym)]), 0.015) * best_px
                                    sl_px = min(sl_px, best_px + trail_atr_mult * atr_abs)
                            hit_sl = h >= sl_px
                        if hit_sl:
                            eq += ntl * d * (sl_px / entry - 1.0) - ntl * fee_side
                            pos.pop(sym, None)
                        else:
                            pos[sym][3] = sl_px
                            pos[sym][4] = best_px

                    # Mark-to-market equity
                    mtm = eq
                    for sym, (d, ntl, entry, _, _) in pos.items():
                        if sym in hr_data:
                            mtm += ntl * d * (hr_data[sym][3] / entry - 1.0)
                    eq_curve.append(mtm)
                    pk = max(pk, mtm)
                yr_end[bar_yr] = eq_curve[-1]

        years = (len(eq_curve) - 1) / 8760.0
        m = _metrics(np.array(eq_curve), rebs, years)
        yr_rets = {y: round((yr_end[y] / max(yr_start[y], 1e-9) - 1.0) * 100.0, 1) for y in sorted(yr_start)}
        return m, yr_rets

    print("=== FRONTERA 1H SL-FIRST + TRAILING ATR (S01 BULL+BEAR, 2024-2026) ===")
    results = []
    for vt, sl, tr, dds, ddf in [
        (0.45, 0.04, 0.0, 0.04, 0.10),
        (0.45, 0.06, 0.0, 0.05, 0.12),
        (0.45, 0.08, 0.0, 0.05, 0.12),
        (0.55, 0.06, 0.0, 0.05, 0.12),
        (0.55, 0.08, 0.0, 0.05, 0.12),
        (0.55, 0.08, 2.5, 0.05, 0.12),
        (0.65, 0.08, 0.0, 0.05, 0.12),
        (0.55, 0.10, 0.0, 0.05, 0.12),
    ]:
        m, yr = run_1h_sim(vt=vt, sl_pct=sl, trail_atr_mult=tr, dd_start=dds, dd_full=ddf)
        results.append({"vt": vt, "sl": sl, "trail": tr, **m, "years": yr})
        ys = " | ".join(f"{y}:{v:+.1f}%" for y, v in yr.items())
        print(f"vt={vt:.2f} sl={sl*100:.1f}% tr={tr:.1f} | Final=${m['final_eq']:6.2f} | CAGR={m['cagr_pct']:+6.2f}% | MaxDD={m['max_dd_pct']:5.2f}% | SR={m['sharpe']:+.3f} | Calmar={m['calmar']:.2f} | {ys}")

    Path("artifacts/s01_calmar4_frontier.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
