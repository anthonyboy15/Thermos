"""Factores causales de microestructura Perp-Spot (#4): Basis, Spot vs. Perp CVD y Cuadrante OI."""

from __future__ import annotations

import polars as pl

BASIS_CVD_4H_COLS: list[str] = [
    "perp_spot_basis_bps",
    "z_basis_180b",
    "spot_taker_buy_ratio_4h",
    "spot_vs_perp_cvd_6b",
    "oi_price_quadrant",
]


def aggregate_spot_1h_to_4h(spot_1h_df: pl.DataFrame) -> pl.DataFrame:
    """Agrega velas Spot 1h de Binance a barras 4h alineadas por `bar_4h_id = close_ts_ms // 14_400_000`."""
    if spot_1h_df.is_empty():
        return pl.DataFrame(
            schema={
                "symbol": pl.Utf8,
                "bar_4h_id": pl.Int64,
                "spot_close": pl.Float64,
                "spot_volume": pl.Float64,
                "spot_taker_buy_volume": pl.Float64,
            }
        )
    return (
        spot_1h_df.sort(["symbol", "close_ts_ms"])
        .with_columns((pl.col("close_ts_ms") // 14_400_000).alias("bar_4h_id"))
        .group_by(["symbol", "bar_4h_id"])
        .agg(
            [
                pl.col("close").last().alias("spot_close"),
                pl.col("volume").sum().alias("spot_volume"),
                pl.col("taker_buy_volume").sum().alias("spot_taker_buy_volume"),
            ]
        )
        .sort(["symbol", "bar_4h_id"])
    )


def compute_causal_basis_cvd_4h(
    perp_4h_df: pl.DataFrame,
    spot_4h_df: pl.DataFrame,
    z_window: int = 180,
    min_samples: int = 30,
) -> pl.DataFrame:
    """Calcula Basis Perp-Spot, divergencia CVD Spot-vs-Perp y Cuadrante OI-Precio 100% causales."""
    df = perp_4h_df.join(spot_4h_df, on=["symbol", "bar_4h_id"], how="left").sort(["symbol", "bar_4h_id"])

    for col in ("taker_buy_ratio_4h", "ret_6b", "oi_chg_6b"):
        if col not in df.columns:
            df = df.with_columns(pl.lit(0.0).alias(col))

    df = df.with_columns(
        [
            pl.when(pl.col("spot_close") > 1e-12)
            .then(((pl.col("close") / pl.col("spot_close")) - 1.0) * 10_000.0)
            .otherwise(0.0)
            .clip(-500.0, 500.0)
            .alias("perp_spot_basis_bps"),
            pl.when(pl.col("spot_volume") > 1e-9)
            .then((pl.col("spot_taker_buy_volume") / pl.col("spot_volume")).clip(0.0, 1.0))
            .otherwise(0.5)
            .alias("spot_taker_buy_ratio_4h"),
        ]
    )

    m_b = pl.col("perp_spot_basis_bps").rolling_mean(z_window, min_samples=min_samples).over("symbol")
    s_b = pl.col("perp_spot_basis_bps").rolling_std(z_window, min_samples=min_samples).over("symbol")
    spot_cvd_6b = (pl.col("spot_taker_buy_ratio_4h") - 0.5).rolling_mean(6, min_samples=2).over("symbol")
    perp_cvd_6b = (pl.col("taker_buy_ratio_4h") - 0.5).rolling_mean(6, min_samples=2).over("symbol")

    df = df.with_columns(
        [
            pl.when(s_b > 1e-9)
            .then(((pl.col("perp_spot_basis_bps") - m_b) / s_b).clip(-4.0, 4.0))
            .otherwise(0.0)
            .alias("z_basis_180b"),
            (spot_cvd_6b - perp_cvd_6b).fill_null(0.0).alias("spot_vs_perp_cvd_6b"),
            (pl.col("ret_6b").fill_null(0.0).sign() * pl.col("oi_chg_6b").fill_null(0.0).sign()).alias(
                "oi_price_quadrant"
            ),
        ]
    )
    return df
