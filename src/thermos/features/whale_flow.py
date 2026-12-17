"""Factores causales de seguimiento de ballenas CEX (Smart Money vs. Retail) en 4h."""

from __future__ import annotations

import numpy as np
import polars as pl

WHALE_4H_FEATURE_COLS: list[str] = [
    "whale_retail_spread",
    "whale_size_skew",
    "z_whale_div_180b",
    "whale_oi_confirm",
]


def aggregate_metrics_5m_to_4h(metrics_df: pl.DataFrame) -> pl.DataFrame:
    """Agrega métricas 5m de Binance Vision a barras 4h usando solo observaciones disponibles <= cierre 4h."""
    if metrics_df.is_empty():
        return pl.DataFrame(
            schema={
                "symbol": pl.Utf8,
                "bar_4h_id": pl.Int64,
                "sum_open_interest": pl.Float64,
                "count_toptrader_ls_ratio": pl.Float64,
                "sum_toptrader_ls_ratio": pl.Float64,
                "count_ls_ratio": pl.Float64,
                "sum_taker_ls_vol_ratio": pl.Float64,
            }
        )

    return (
        metrics_df.sort(["symbol", "available_ts_ms"])
        .with_columns(((pl.col("available_ts_ms") - 1) // 14_400_000).alias("bar_4h_id"))
        .group_by(["symbol", "bar_4h_id"])
        .agg(
            [
                pl.col("sum_open_interest").last().alias("sum_open_interest"),
                pl.col("count_toptrader_ls_ratio").last().alias("count_toptrader_ls_ratio"),
                pl.col("sum_toptrader_ls_ratio").last().alias("sum_toptrader_ls_ratio"),
                pl.col("count_ls_ratio").last().alias("count_ls_ratio"),
                pl.col("sum_taker_ls_vol_ratio").mean().alias("sum_taker_ls_vol_ratio"),
            ]
        )
        .sort(["symbol", "bar_4h_id"])
    )


def compute_causal_whale_features_4h(
    bars_4h: pl.DataFrame,
    z_window: int = 180,
    min_samples: int = 30,
) -> pl.DataFrame:
    """Calcula divergencia Ballenas Top-20% vs. Retail 100% causal sobre barras 4h."""
    df = bars_4h.sort(["symbol", "bar_4h_id"])
    for col in ("sum_toptrader_ls_ratio", "count_toptrader_ls_ratio", "count_ls_ratio"):
        if col not in df.columns:
            df = df.with_columns(pl.lit(1.0).alias(col))
    if "oi_chg_6b" not in df.columns:
        df = df.with_columns(pl.lit(0.0).alias("oi_chg_6b"))

    df = df.with_columns(
        [
            (
                pl.col("sum_toptrader_ls_ratio").fill_null(1.0).clip(lower_bound=1e-4).log()
                - pl.col("count_ls_ratio").fill_null(1.0).clip(lower_bound=1e-4).log()
            ).alias("whale_retail_spread"),
            (
                pl.col("sum_toptrader_ls_ratio").fill_null(1.0).clip(lower_bound=1e-4).log()
                - pl.col("count_toptrader_ls_ratio").fill_null(1.0).clip(lower_bound=1e-4).log()
            ).alias("whale_size_skew"),
        ]
    )

    m_sp = pl.col("whale_retail_spread").rolling_mean(z_window, min_samples=min_samples).over("symbol")
    s_sp = pl.col("whale_retail_spread").rolling_std(z_window, min_samples=min_samples).over("symbol")

    df = df.with_columns(
        pl.when(s_sp > 1e-9)
        .then(((pl.col("whale_retail_spread") - m_sp) / s_sp).clip(-4.0, 4.0))
        .otherwise(0.0)
        .alias("z_whale_div_180b")
    )
    df = df.with_columns(
        (pl.col("z_whale_div_180b") * np.sign(1.0) * pl.col("oi_chg_6b").fill_null(0.0).sign()).alias(
            "whale_oi_confirm"
        )
    )
    return df
