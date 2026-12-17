"""Tests Bloque 2: causalidad Basis/CVD (#4), Capa Emocional (#5), Macro/ETFs (#6) y HL Whales (#7)."""

from __future__ import annotations

import numpy as np
import polars as pl

from thermos.data_contract.collectors_whales_macro import (
    compute_causal_macro_etf_features_4h,
    compute_macro_event_blackout_mask,
    parse_hyperliquid_clearinghouse_positions,
    select_smart_hyperliquid_vaults,
)
from thermos.features.microstructure_basis import (
    BASIS_CVD_4H_COLS,
    aggregate_spot_1h_to_4h,
    compute_causal_basis_cvd_4h,
)
from thermos.features.narrative_ortho import compute_causal_narrative_features


def test_basis_cvd_and_narrative_zero_lookahead() -> None:
    n_bars = 240
    t0 = 1704067200000
    perp_rows, spot_rows = [], []
    for sym, px0 in (("BTCUSDT", 50000.0), ("ETHUSDT", 2500.0)):
        for b in range(n_bars):
            close_ms = t0 + (b + 1) * 14_400_000 - 1
            px = px0 * (1.0 + 0.001 * b)
            perp_rows.append(
                {
                    "symbol": sym,
                    "bar_4h_id": close_ms // 14_400_000,
                    "close_ts_ms": close_ms,
                    "close": px * 1.001,
                    "taker_buy_ratio_4h": 0.52,
                    "ret_6b": 0.01,
                    "oi_chg_6b": 0.02,
                    "wiki_views": 3000.0 + 10.0 * b,
                    "fng_value": 50.0 + 20.0 * np.sin(b / 10.0),
                }
            )
            spot_rows.append(
                {
                    "symbol": sym,
                    "close_ts_ms": close_ms,
                    "close": px,
                    "volume": 1000.0,
                    "taker_buy_volume": 560.0,
                }
            )

    perp_df = pl.DataFrame(perp_rows)
    spot_df = pl.DataFrame(spot_rows)
    cutoff_b = (t0 + 180 * 14_400_000 - 1) // 14_400_000
    cutoff_ms = (cutoff_b + 1) * 14_400_000 - 1

    spot_pert = spot_df.with_columns(
        pl.when(pl.col("close_ts_ms") > cutoff_ms).then(pl.col("close") * 0.5).otherwise(pl.col("close")).alias("close")
    )
    perp_pert = perp_df.with_columns(
        pl.when(pl.col("close_ts_ms") > cutoff_ms).then(pl.col("fng_value") * 0.1).otherwise(pl.col("fng_value")).alias("fng_value")
    )

    res_o = compute_causal_narrative_features(
        compute_causal_basis_cvd_4h(perp_df, aggregate_spot_1h_to_4h(spot_df))
    ).filter(pl.col("bar_4h_id") <= cutoff_b)
    res_p = compute_causal_narrative_features(
        compute_causal_basis_cvd_4h(perp_pert, aggregate_spot_1h_to_4h(spot_pert))
    ).filter(pl.col("bar_4h_id") <= cutoff_b)

    for col in BASIS_CVD_4H_COLS + ["z_attention", "z_sentiment_ortho"]:
        assert np.allclose(
            res_o[col].fill_null(0.0).to_numpy(),
            res_p[col].fill_null(0.0).to_numpy(),
            atol=1e-12,
        ), f"Fuga temporal en {col}"


def test_macro_etfs_blackout_and_hl_vaults_parser() -> None:
    t0 = 1704067200000
    macro_df = pl.DataFrame(
        [
            {"ticker": t, "available_ts_ms": t0 + d * 86_400_000, "close": 100.0 + d}
            for t in ("IBIT", "QQQ", "DX-Y.NYB")
            for d in range(10)
        ]
    )
    bars_ts = [t0 + i * 14_400_000 for i in range(60)]
    aligned = compute_causal_macro_etf_features_4h(bars_ts, macro_df)
    assert aligned.height == 60
    assert "macro_risk_on_score" in aligned.columns

    mask = compute_macro_event_blackout_mask(
        [1704110400000, 1704200000000],
        [{"country": "USD", "impact": "High", "date": "2024-01-01T12:00:00+00:00"}],
    )
    assert mask == [True, False]

    net = parse_hyperliquid_clearinghouse_positions(
        {
            "assetPositions": [
                {"position": {"coin": "BTC", "szi": "1.5", "positionValue": "120000"}},
                {"position": {"coin": "ETH", "szi": "-10.0", "positionValue": "30000"}},
            ]
        }
    )
    assert net["BTC"] == 120000.0 and net["ETH"] == -30000.0

    addrs = select_smart_hyperliquid_vaults(
        [
            {"summary": {"vaultAddress": "0x1", "tvl": 500000, "isClosed": False}, "apr": 0.45},
            {"summary": {"vaultAddress": "0x2", "tvl": 5000, "isClosed": False}, "apr": 5.0},
            {"summary": {"vaultAddress": "0x3", "tvl": 300000, "isClosed": True}, "apr": 0.90},
        ]
    )
    assert addrs == ["0x1"]
