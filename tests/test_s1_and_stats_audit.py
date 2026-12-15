"""Tests de S1 Long vs Short separado, funding horario 1h, DSR Pearson y notebooks Colab."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from thermos.features.derivatives_flush import compute_causal_derivatives_features
from thermos.signals.candidates import evaluate_m1_long, evaluate_s1v2_panic_long
from thermos.signals.gates import GateSnapshot
from thermos.validation.backtest_sim import run_candidate_backtest, run_causal_backtest
from thermos.validation.stats_audit import (
    append_trial_ledger,
    compute_cscv_pbo,
    compute_deflated_sharpe_ratio,
    purged_walk_forward_splits,
)


def _synthetic_hl_df(n_bars: int = 240) -> pl.DataFrame:
    ts = [1704067200000 + i * 3_600_000 for i in range(n_bars)]
    closes = [2500.0 + 18.0 * np.sin(i / 6.0) for i in range(n_bars)]
    opens = [closes[max(0, i - 1)] for i in range(n_bars)]
    highs = [max(o, c) + 22.0 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 22.0 for o, c in zip(opens, closes)]
    oi = [100_000.0 for _ in range(n_bars)]
    funding = [0.0001 for _ in range(n_bars)]  # +1 bp/hora
    taker = [1.0 for _ in range(n_bars)]

    # Inyectar evento claro de purga Long Reversal en barra 120 seguido de rebote
    oi[120] = 75_000.0
    funding[120] = -0.0008
    taker[120] = 1.4
    lows[120] = closes[119] - 90.0
    closes[120] = closes[119] - 5.0
    highs[120] = closes[119] + 5.0
    for k in range(121, 135):
        opens[k] = closes[k - 1]
        closes[k] = opens[k] + 20.0
        highs[k] = closes[k] + 5.0
        lows[k] = opens[k] - 5.0

    return pl.DataFrame(
        {
            "symbol": ["ETH"] * n_bars,
            "open_ts_ms": [t - 3_600_000 for t in ts],
            "close_ts_ms": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "sum_open_interest": oi,
            "funding_rate": funding,
            "sum_taker_ls_vol_ratio": taker,
            "funding_interval_hours": [1] * n_bars,  # Funding horario Hyperliquid
        }
    )


def test_s1_long_and_short_evaluated_independently_with_hourly_funding() -> None:
    df = compute_causal_derivatives_features(_synthetic_hl_df(), z_window_bars=72, min_samples=24)
    res_long = run_causal_backtest(df, mode="LONG_ONLY", round_trip_cost_bps=20.0)
    res_short = run_causal_backtest(df, mode="SHORT_ONLY", round_trip_cost_bps=20.0)

    assert res_long.total_trades >= 1
    assert all(t.direction == 1 for t in res_long.trades)
    assert res_short.total_trades == 0
    # Funding horario fue cobrado/descontado sobre las barras mantenidas
    assert res_long.trades[0].funding_return != 0.0


def _synthetic_directional_df(direction: int, funding_val: float, same_bar_sl_tp: bool = False) -> pl.DataFrame:
    n_bars = 160
    ts = [1704067200000 + i * 3_600_000 for i in range(n_bars)]
    closes = [2500.0 + 18.0 * np.sin(i / 6.0) for i in range(n_bars)]
    opens = [closes[max(0, i - 1)] for i in range(n_bars)]
    highs = [max(o, c) + 28.0 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 28.0 for o, c in zip(opens, closes)]
    oi = [100_000.0 for _ in range(n_bars)]
    funding = [funding_val for _ in range(n_bars)]
    taker = [1.0 for _ in range(n_bars)]

    # Barra de señal en 120 (entrada en Open de barra 121)
    oi[120] = 72_000.0
    if direction == 1:
        funding[120] = funding_val - 0.0020
        taker[120] = 1.6
        lows[120] = closes[119] - 80.0
        closes[120] = closes[119] - 5.0
        highs[120] = closes[119] + 5.0
    else:
        funding[120] = funding_val + 0.0020
        taker[120] = 0.4
        highs[120] = closes[119] + 80.0
        closes[120] = closes[119] + 5.0
        lows[120] = closes[119] - 5.0

    # Barra 121: apertura de posición
    opens[121] = closes[120]
    if same_bar_sl_tp:
        # Toca simultáneamente SL y TP en la misma vela de entrada (±10%)
        highs[121] = opens[121] * 1.12
        lows[121] = opens[121] * 0.88
        closes[121] = opens[121]
    else:
        # Mantener vivo exactamente 3 barras (121, 122, 123) y cerrar en barra 124 por TP
        for k in (121, 122, 123):
            opens[k] = closes[k - 1]
            closes[k] = opens[k]
            highs[k] = opens[k] * 1.005
            lows[k] = opens[k] * 0.995
            funding[k] = funding_val
        opens[124] = closes[123]
        funding[124] = funding_val
        if direction == 1:
            highs[124] = opens[121] * 1.12
            lows[124] = opens[121] * 0.995
            closes[124] = opens[121] * 1.10
        else:
            lows[124] = opens[121] * 0.88
            highs[124] = opens[121] * 1.005
            closes[124] = opens[121] * 0.90

    return pl.DataFrame(
        {
            "symbol": ["ETH"] * n_bars,
            "open_ts_ms": [t - 3_600_000 for t in ts],
            "close_ts_ms": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "sum_open_interest": oi,
            "funding_rate": funding,
            "sum_taker_ls_vol_ratio": taker,
            "funding_interval_hours": [1] * n_bars,
        }
    )


def test_same_bar_sl_and_tp_resolves_pessimistic_sl_first() -> None:
    df_long = compute_causal_derivatives_features(_synthetic_directional_df(1, 0.0001, same_bar_sl_tp=True), z_window_bars=72, min_samples=24)
    res_long = run_causal_backtest(df_long, mode="LONG_ONLY", round_trip_cost_bps=20.0)
    assert res_long.total_trades >= 1
    assert res_long.trades[0].exit_reason == "STOP_LOSS"
    assert res_long.trades[0].gross_return < 0.0

    df_short = compute_causal_derivatives_features(_synthetic_directional_df(-1, 0.0001, same_bar_sl_tp=True), z_window_bars=72, min_samples=24)
    res_short = run_causal_backtest(df_short, mode="SHORT_ONLY", round_trip_cost_bps=20.0)
    assert res_short.total_trades >= 1
    assert res_short.trades[0].exit_reason == "STOP_LOSS"
    assert res_short.trades[0].gross_return < 0.0


def test_funding_sign_asymmetry_long_vs_short() -> None:
    # Funding positivo (+0.001/h): LONG paga (< 0), SHORT cobra (> 0)
    df_l_pos = compute_causal_derivatives_features(_synthetic_directional_df(1, +0.0010, same_bar_sl_tp=False), z_window_bars=72, min_samples=24)
    res_l_pos = run_causal_backtest(df_l_pos, mode="LONG_ONLY", round_trip_cost_bps=20.0)
    assert res_l_pos.total_trades >= 1
    assert res_l_pos.trades[0].funding_return == pytest.approx(-0.0040, abs=1e-9)

    df_s_pos = compute_causal_derivatives_features(_synthetic_directional_df(-1, +0.0010, same_bar_sl_tp=False), z_window_bars=72, min_samples=24)
    res_s_pos = run_causal_backtest(df_s_pos, mode="SHORT_ONLY", round_trip_cost_bps=20.0)
    assert res_s_pos.total_trades >= 1
    assert res_s_pos.trades[0].funding_return == pytest.approx(+0.0040, abs=1e-9)

    # Funding negativo (-0.001/h): LONG cobra (> 0), SHORT paga (< 0)
    df_l_neg = compute_causal_derivatives_features(_synthetic_directional_df(1, -0.0010, same_bar_sl_tp=False), z_window_bars=72, min_samples=24)
    res_l_neg = run_causal_backtest(df_l_neg, mode="LONG_ONLY", round_trip_cost_bps=20.0)
    assert res_l_neg.total_trades >= 1
    assert res_l_neg.trades[0].funding_return == pytest.approx(+0.0040, abs=1e-9)

    df_s_neg = compute_causal_derivatives_features(_synthetic_directional_df(-1, -0.0010, same_bar_sl_tp=False), z_window_bars=72, min_samples=24)
    res_s_neg = run_causal_backtest(df_s_neg, mode="SHORT_ONLY", round_trip_cost_bps=20.0)
    assert res_s_neg.total_trades >= 1
    assert res_s_neg.trades[0].funding_return == pytest.approx(-0.0040, abs=1e-9)


def test_dsr_pearson_kurtosis_pbo_and_ledger(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    r_signal = rng.normal(0.0004, 0.003, size=1000)
    dsr_1 = compute_deflated_sharpe_ratio(r_signal, n_trials=1)
    dsr_200 = compute_deflated_sharpe_ratio(r_signal, n_trials=200)
    assert 0.0 <= dsr_200 < dsr_1 <= 1.0

    splits = purged_walk_forward_splits(n_samples=600, n_splits=4, purge_bars=24)
    assert all(tr[-1] < te[0] - 20 for tr, te in splits)

    mat = rng.normal(0.0001, 0.01, size=(400, 6))
    pbo = compute_cscv_pbo(mat, n_partitions=8)
    assert 0.0 <= pbo <= 1.0

    ledger = tmp_path / "trials.jsonl"
    append_trial_ledger(ledger, {"tag": "test_trial", "sharpe": 1.1})
    row = json.loads(ledger.read_text().strip())
    assert row["tag"] == "test_trial"


def test_colab_notebooks_valid_json_and_no_oanda() -> None:
    nbs = sorted(glob.glob("colab/*.ipynb"))
    assert len(nbs) == 5
    for path in nbs:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 3

    assert not Path("src/thermos/execution/oanda_oms.py").exists()


def test_m1_and_s1v2_candidate_signals_and_dvol_tightening() -> None:
    gates = GateSnapshot()
    # M1 normal pasa con mom_168h = +5.0%, pero con DVOL>p90 exige +6.0% (Ajuste 1)
    m1_ok = evaluate_m1_long(0.050, 0.2, 0.5, 0.0065, dvol_high_regime=False, gates=gates)
    m1_dvol = evaluate_m1_long(0.050, 0.2, 0.5, 0.0065, dvol_high_regime=True, gates=gates)
    assert m1_ok.direction == 1
    assert m1_dvol.direction == 0

    # S1v2 no exige z_funding < -1.5 ni ATR_1h >= 100bps (usa escala sqrt(H)*ATR_1h)
    s1v2_ok = evaluate_s1v2_panic_long(-2.0, -1.5, 62.0, True, 0.0065, dvol_high_regime=False, gates=gates)
    assert s1v2_ok.direction == 1
    assert s1v2_ok.reason == "S1V2_PANIC_REVERSAL"

    # Verificar que run_candidate_backtest corre limpio sobre sintético
    df = compute_causal_derivatives_features(_synthetic_hl_df(), z_window_bars=72, min_samples=24)
    res_m1 = run_candidate_backtest(df, strategy="M1", mode="BOTH", round_trip_cost_bps=20.0)
    assert res_m1.initial_equity_usd == 50.0
