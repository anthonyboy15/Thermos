"""Auditoría Walk-Forward OOS (2024-2026): S01 actual vs. S01 Multi-Régimen (Bull + Range + Bear)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from thermos.rl.qrsac_v3 import AsymmetricLeverageActor
from thermos.rl.train_qrsac_v2 import build_walkforward_folds, compute_causal_lgbm_priors
from thermos.rl.train_qrsac_v3 import select_meta_features
from thermos.strategies.regime_orchestrator import (
    blend_multi_regime_weights,
    compute_bear_specialist_weights_np,
    compute_range_specialist_weights_np,
    compute_regime_probabilities_np,
)


def _metrics_from_bar_returns(bar_rets: np.ndarray, rebalances: int, years: float) -> dict[str, Any]:
    eq = np.cumprod(1.0 + bar_rets)
    tot = float(eq[-1] - 1.0)
    cagr = float((max(eq[-1], 1e-6) ** (1.0 / max(years, 1e-6)) - 1.0) * 100.0)
    peaks = np.maximum.accumulate(eq)
    max_dd = float(np.max((peaks - eq) / np.maximum(peaks, 1e-9)) * 100.0)
    ann_factor = 2190.0  # 6 barras 4h/día * 365
    sr = float((np.mean(bar_rets) / max(np.std(bar_rets), 1e-12)) * np.sqrt(ann_factor))
    calmar = float(cagr / max(max_dd, 1e-6))
    return {
        "total_return_pct": round(tot * 100.0, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sr, 3),
        "max_dd_pct": round(max_dd, 2),
        "calmar": round(calmar, 3),
        "rebalances": rebalances,
    }


def _sim_weights(
    w_seq: np.ndarray,
    exec_ret: np.ndarray,
    exec_fund: np.ndarray,
    c_rt: float = 0.0008,
    deadband: float = 0.06,
    min_notional_weight: float = 0.105,
) -> tuple[np.ndarray, int]:
    """Simula retornos netos 4h por barra con deadband, comisiones y funding real."""
    T, N = w_seq.shape
    w_cur = np.zeros(N, dtype=np.float64)
    rets = np.zeros(T, dtype=np.float64)
    reb = 0
    for t in range(T):
        w_t = w_seq[t].astype(np.float64)
        # Mínimo $10.50 sobre $100 (peso >= 0.105)
        if min_notional_weight > 0:
            w_t = np.where(np.abs(w_t) >= min_notional_weight, w_t, 0.0)
        if np.max(np.abs(w_t - w_cur)) >= deadband:
            turnover = float(np.sum(np.abs(w_t - w_cur)))
            cost = turnover * (c_rt * 0.5)
            w_cur = w_t
            reb += 1
        else:
            cost = 0.0
        pnl = float(np.sum(w_cur * exec_ret[t])) - float(np.sum(w_cur * exec_fund[t])) - cost
        rets[t] = pnl
    return rets, reb


def main() -> None:
    npz = np.load("data/processed/panel_4h_v2_tensors_2021_2026.npz", allow_pickle=True)
    ts_ms = npz["timestamps_ms"]
    fnames = [str(x) for x in npz["feature_names"]]
    idx = {name: i for i, name in enumerate(fnames)}
    raw_features = npz["features"].astype(np.float32)
    exec_ret = npz["exec_ret"].astype(np.float32)
    exec_fund = npz["exec_fund"].astype(np.float32)
    aux_ret_6b = npz["aux_ret_6b"].astype(np.float32)
    aux_ret_18b = npz["aux_ret_18b"].astype(np.float32)

    folds = build_walkforward_folds(ts_ms)
    meta_base = select_meta_features(raw_features, fnames)
    ckpt_dir = Path("artifacts/qrsac_v3_run1")

    w_bull_all, w_range_all, w_bear_all, w_master_all = [], [], [], []
    w_shield_b_all = []
    ret_all, fund_all, years_all = [], [], []

    for fold in folds:
        ckpts = sorted(ckpt_dir.glob(f"best_fold{fold.fold_id}_seed*.pt"))
        if not ckpts:
            continue
        priors = compute_causal_lgbm_priors(raw_features, aux_ret_6b, aux_ret_18b, train_end_idx=fold.train_end_idx, n_estimators=120)
        fold_meta = np.concatenate([meta_base, priors], axis=-1)

        actors, meds, iqrs = [], [], []
        for p in ckpts:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            act = AsymmetricLeverageActor(n_assets=3, n_features=14, d_model=32, hidden_dim=128)
            act.load_state_dict(ck["actor_state_dict"])
            act.eval()
            actors.append(act)
            meds.append(np.asarray(ck["scaler_median"], dtype=np.float32))
            iqrs.append(np.maximum(np.asarray(ck["scaler_iqr"], dtype=np.float32), 1e-6))

        t0, t1 = fold.test_start_idx, fold.test_end_idx
        T_f = t1 - t0
        wb = np.zeros((T_f, 3), dtype=np.float32)
        wsb = np.zeros((T_f, 3), dtype=np.float32)
        wr = np.zeros((T_f, 3), dtype=np.float32)
        wbe = np.zeros((T_f, 3), dtype=np.float32)
        wm = np.zeros((T_f, 3), dtype=np.float32)

        w_prev = np.zeros(3, dtype=np.float32)
        dd_bull = dd_range = dd_bear = 0.0
        eq_b = pk_b = eq_r = pk_r = eq_be = pk_be = 1.0

        with torch.no_grad():
            for k in range(T_f):
                t = t0 + k
                x_raw = fold_meta[t]  # [3, 14]
                if k % 6 == 0:
                    # 1. Bull specialist (QR-SAC v3 5-seed ensemble)
                    gl = float(np.sum(np.abs(w_prev)))
                    ne = float(np.sum(w_prev))
                    rvol = float(np.mean(raw_features[t, :, idx["rvol_60b"]]))
                    pstate = torch.tensor([[w_prev[0], w_prev[1], w_prev[2], gl, ne, dd_bull, 0.0, rvol]], dtype=torch.float32)
                    preds = []
                    for act, med, iqr in zip(actors, meds, iqrs):
                        xn = np.clip((x_raw - med) / iqr, -10.0, 10.0)
                        w_s, _ = act.act_deterministic(torch.tensor(xn).view(1, 1, 3, 14), pstate)
                        preds.append(w_s[0].numpy())
                    w_bull = np.mean(preds, axis=0)
                    # Escudo BTC (SHIELD_B baseline)
                    b120 = float(raw_features[t, 0, idx["btc_dist_sma120"]])
                    b300 = float(raw_features[t, 0, idx["btc_dist_sma300"]])
                    w_sb = np.where((b120 < 0 and b300 < 0) & (w_bull > 0), 0.0, w_bull)

                    # 2. Range specialist (lateral mean-reversion + funding carry)
                    w_rng = compute_range_specialist_weights_np(
                        vwap_dist_6b=raw_features[t, :, idx["vwap_dist_6b"]],
                        rsi_norm_30b=raw_features[t, :, idx["rsi_norm_30b"]],
                        ret_6b=raw_features[t, :, idx["ret_6b"]],
                        z_funding_180b=raw_features[t, :, idx["z_funding_180b"]],
                        adx_norm_14b=raw_features[t, :, idx["adx_norm_14b"]],
                        bb_width_norm_20b=raw_features[t, :, idx["bb_width_norm_20b"]],
                    )

                    # 3. Bear specialist (trend short + bounce fade)
                    w_br = compute_bear_specialist_weights_np(
                        dist_sma120=raw_features[t, :, idx["dist_sma120"]],
                        dist_sma300=raw_features[t, :, idx["dist_sma300"]],
                        ret_18b=raw_features[t, :, idx["ret_18b"]],
                        ret_42b=raw_features[t, :, idx["ret_42b"]],
                        vwap_dist_6b=raw_features[t, :, idx["vwap_dist_6b"]],
                        rsi_norm_30b=raw_features[t, :, idx["rsi_norm_30b"]],
                        z_funding_180b=raw_features[t, :, idx["z_funding_180b"]],
                        obv_roc_20b=raw_features[t, :, idx["obv_roc_20b"]],
                        btc_dist_sma120=b120,
                        btc_dist_sma300=b300,
                    )

                    # 4. Orchestrator (pesos continuos + freno de salud DD > 6%)
                    btc_adx = float(raw_features[t, 0, idx["adx_norm_14b"]])
                    reg = compute_regime_probabilities_np(b120, b300, btc_adx, dd_bull, dd_range, dd_bear)
                    w_m, _ = blend_multi_regime_weights(w_sb, w_rng, w_br, reg, scale_mult=1.0)
                    w_prev = w_m
                wb[k] = wb[k - 1] if (k % 6 != 0) else w_bull
                wsb[k] = wsb[k - 1] if (k % 6 != 0) else w_sb
                wr[k] = wr[k - 1] if (k % 6 != 0) else w_rng
                wbe[k] = wbe[k - 1] if (k % 6 != 0) else w_br
                wm[k] = w_prev

                # Actualizar curvas sombra de salud (causal: usa t actual después de decidir)
                eq_b *= 1.0 + float(np.sum(wb[k] * exec_ret[t]) - np.sum(wb[k] * exec_fund[t]))
                pk_b = max(pk_b, eq_b); dd_bull = (pk_b - eq_b) / pk_b
                eq_r *= 1.0 + float(np.sum(wr[k] * exec_ret[t]) - np.sum(wr[k] * exec_fund[t]))
                pk_r = max(pk_r, eq_r); dd_range = (pk_r - eq_r) / pk_r
                eq_be *= 1.0 + float(np.sum(wbe[k] * exec_ret[t]) - np.sum(wbe[k] * exec_fund[t]))
                pk_be = max(pk_be, eq_be); dd_bear = (pk_be - eq_be) / pk_be

        yr = np.full(T_f, datetime.fromtimestamp(int(ts_ms[t0]) / 1000, tz=timezone.utc).year)
        w_bull_all.append(wb); w_shield_b_all.append(wsb); w_range_all.append(wr); w_bear_all.append(wbe); w_master_all.append(wm)
        ret_all.append(exec_ret[t0:t1]); fund_all.append(exec_fund[t0:t1]); years_all.append(yr)

    WB = np.concatenate(w_bull_all); WSB = np.concatenate(w_shield_b_all)
    WR = np.concatenate(w_range_all); WBE = np.concatenate(w_bear_all); WM = np.concatenate(w_master_all)
    ER = np.concatenate(ret_all); EF = np.concatenate(fund_all); YR = np.concatenate(years_all)
    n_years = len(ER) * 4.0 / 8760.0

    print(f"=== AUDITORÍA WALK-FORWARD OOS 2024-2026 ({len(ER)} barras 4h = {n_years:.3f} años) | Maker 8bps ===")
    rb_b, reb_b = _sim_weights(WB, ER, EF, c_rt=0.0008)
    rb_sb, reb_sb = _sim_weights(WSB, ER, EF, c_rt=0.0008)
    rb_r, reb_r = _sim_weights(WR, ER, EF, c_rt=0.0008)
    rb_be, reb_be = _sim_weights(WBE, ER, EF, c_rt=0.0008)
    rb_m, reb_m = _sim_weights(WM, ER, EF, c_rt=0.0008)
    rb_m15, reb_m15 = _sim_weights(np.clip(WM * 1.5, -0.95, 2.0), ER, EF, c_rt=0.0008)
    rb_mt, reb_mt = _sim_weights(WM, ER, EF, c_rt=0.0020)

    summary = {
        "BULL_QRSAC_V3_RAW": _metrics_from_bar_returns(rb_b, reb_b, n_years),
        "S01_BASELINE_SHIELD_B": _metrics_from_bar_returns(rb_sb, reb_sb, n_years),
        "SPECIALIST_RANGE_ONLY": _metrics_from_bar_returns(rb_r, reb_r, n_years),
        "SPECIALIST_BEAR_ONLY": _metrics_from_bar_returns(rb_be, reb_be, n_years),
        "MASTER_S01_1.0x_MAKER": _metrics_from_bar_returns(rb_m, reb_m, n_years),
        "MASTER_S01_1.5x_MAKER": _metrics_from_bar_returns(rb_m15, reb_m15, n_years),
        "MASTER_S01_1.0x_TAKER": _metrics_from_bar_returns(rb_mt, reb_mt, n_years),
    }
    for k, v in summary.items():
        print(f"  {k:24s} | Ret={v['total_return_pct']:+7.2f}% | CAGR={v['cagr_pct']:+6.2f}%/yr | SR={v['sharpe']:+.3f} | MaxDD={v['max_dd_pct']:5.2f}% | Calmar={v['calmar']:.3f} | Reb={v['rebalances']}")

    corr = np.corrcoef(np.vstack([rb_sb, rb_r, rb_be]))
    print("\n=== CORRELACIÓN (SHIELD_B, RANGE, BEAR) ===")
    print(np.round(corr, 3))

    print("\n=== DESGLOSE POR AÑO (SHIELD_B vs MASTER 1.0x vs MASTER 1.5x) ===")
    for y in sorted(set(YR.tolist())):
        m = YR == y
        ny = float(np.sum(m) * 4.0 / 8760.0)
        sb_y = _metrics_from_bar_returns(rb_sb[m], 0, ny)
        r_y = _metrics_from_bar_returns(rb_r[m], 0, ny)
        be_y = _metrics_from_bar_returns(rb_be[m], 0, ny)
        ms_y = _metrics_from_bar_returns(rb_m[m], 0, ny)
        print(f"  {y}: SHIELD_B={sb_y['total_return_pct']:+6.1f}% (DD {sb_y['max_dd_pct']:4.1f}%) | RANGE={r_y['total_return_pct']:+6.1f}% | BEAR={be_y['total_return_pct']:+6.1f}% | MASTER_1x={ms_y['total_return_pct']:+6.1f}% (DD {ms_y['max_dd_pct']:4.1f}%)")

    Path("artifacts/s01_multiregime_audit.json").write_text(
        json.dumps({"summary": summary, "corr": np.round(corr, 4).tolist()}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
