"""Tests Bloque 1: Ballenas CEX sin fuga temporal, Vol-Targeting, DD Brake y Maker ALO OMS."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch

from thermos.execution.hyperliquid_oms import HyperliquidOMS, OMSConfig
from thermos.features.whale_flow import (
    WHALE_4H_FEATURE_COLS,
    aggregate_metrics_5m_to_4h,
    compute_causal_whale_features_4h,
)
from thermos.signals.portfolio_fusion import (
    Block1RiskConfig,
    apply_vol_target_and_dd_brake,
    apply_whale_divergence_tilt,
    concentrate_for_min_notional,
)


def test_whale_flow_zero_lookahead() -> None:
    n_bars = 260
    t0 = 1704067200000
    rows = []
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        for b in range(n_bars):
            ts_avail = t0 + (b + 1) * 14_400_000 - 60_000
            rows.append(
                {
                    "symbol": sym,
                    "event_ts_ms": ts_avail - 60_000,
                    "available_ts_ms": ts_avail,
                    "sum_open_interest": 100_000.0 + 50.0 * b,
                    "count_toptrader_ls_ratio": 1.2 + 0.1 * np.sin(b / 7.0),
                    "sum_toptrader_ls_ratio": 1.4 + 0.25 * np.cos(b / 9.0),
                    "count_ls_ratio": 1.0 + 0.15 * np.sin(b / 5.0),
                    "sum_taker_ls_vol_ratio": 1.05,
                }
            )
    df = pl.DataFrame(rows)
    cutoff_bar = (t0 + 190 * 14_400_000) // 14_400_000
    cutoff_ms = (cutoff_bar + 1) * 14_400_000

    df_pert = df.with_columns(
        pl.when(pl.col("available_ts_ms") > cutoff_ms)
        .then(pl.col("sum_toptrader_ls_ratio") * 4.0)
        .otherwise(pl.col("sum_toptrader_ls_ratio"))
        .alias("sum_toptrader_ls_ratio")
    )

    b_orig = compute_causal_whale_features_4h(
        aggregate_metrics_5m_to_4h(df).with_columns(pl.lit(0.01).alias("oi_chg_6b"))
    ).filter(pl.col("bar_4h_id") <= cutoff_bar)
    b_pert = compute_causal_whale_features_4h(
        aggregate_metrics_5m_to_4h(df_pert).with_columns(pl.lit(0.01).alias("oi_chg_6b"))
    ).filter(pl.col("bar_4h_id") <= cutoff_bar)

    assert b_orig.height == b_pert.height
    for col in WHALE_4H_FEATURE_COLS:
        assert np.allclose(
            b_orig[col].fill_null(0.0).to_numpy(),
            b_pert[col].fill_null(0.0).to_numpy(),
            atol=1e-12,
        ), f"Fuga temporal detectada en {col}"


def test_vol_target_dd_brake_whale_tilt_and_min_notional() -> None:
    cfg = Block1RiskConfig()
    w = torch.tensor([[0.15, 0.15, 0.10], [-0.40, 0.60, 0.0]], dtype=torch.float32)
    rvol_low = torch.full((2, 3), 0.25, dtype=torch.float32)
    rvol_high = torch.full((2, 3), 1.20, dtype=torch.float32)
    dd_zero = torch.tensor([0.0, 0.0], dtype=torch.float32)
    dd_high = torch.tensor([0.22, 0.22], dtype=torch.float32)

    w_low = apply_vol_target_and_dd_brake(w, rvol_low, dd_zero, cfg)
    w_high = apply_vol_target_and_dd_brake(w, rvol_high, dd_high, cfg)
    assert (w_low.abs().sum(dim=-1) > w_high.abs().sum(dim=-1)).all()
    assert (w_low >= -0.75 - 1e-5).all() and (w_low <= 2.0 + 1e-5).all()
    assert (w_low.abs().sum(dim=-1) <= 2.5 + 1e-5).all()

    z_whale = torch.tensor([[2.2, 0.0, -2.0], [0.0, 2.0, 0.0]], dtype=torch.float32)
    btc_sma = torch.tensor([[-0.02], [0.05]], dtype=torch.float32)
    w_tilt = apply_whale_divergence_tilt(w, z_whale, btc_sma, cfg)
    assert w_tilt[0, 0] > w[0, 0]
    assert (w_tilt.abs().sum(dim=-1) <= 2.5 + 1e-5).all()

    w_conc = concentrate_for_min_notional(w[:1], min_notional_weight=0.21)
    assert float(w_conc.abs().max().item()) >= 0.39
    assert int((w_conc.abs() > 1e-6).sum().item()) == 1


def test_maker_first_rebalance_plan_respects_ajuste2() -> None:
    oms = HyperliquidOMS(OMSConfig(use_schedule_cancel=False, entry_alo_timeout_sec=60, max_ioc_chase_bps=12.0))
    plan = oms.build_maker_first_rebalance_plan(
        coin="ETH",
        is_buy=True,
        size=0.01,
        best_bid=2500.0,
        best_ask=2501.0,
        stop_loss_px=2400.0,
        take_profit_px=2650.0,
    )
    assert plan["use_schedule_cancel"] is False
    assert plan["grouping"] == "normalTpsl"
    assert plan["primary_orders"][0]["order_type"] == {"limit": {"tif": "Alo"}}
    assert plan["primary_orders"][0]["limit_px"] == 2500.0
    assert plan["fallback_tif"] == "Ioc"
    assert plan["fallback_limit_px"] > 2500.5
