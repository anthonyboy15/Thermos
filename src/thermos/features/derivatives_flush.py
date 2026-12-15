"""Cálculo estrictamente causal (sin fit global) de señales de purga en derivados (S1)."""

from __future__ import annotations

import polars as pl


def _causal_zscore_expr(col_name: str, window: int, min_samples: int) -> pl.Expr:
    mean_expr = pl.col(col_name).rolling_mean(window_size=window, min_samples=min_samples)
    std_expr = pl.col(col_name).rolling_std(window_size=window, min_samples=min_samples)
    return (
        pl.when(std_expr > 1e-12)
        .then((pl.col(col_name) - mean_expr) / std_expr)
        .otherwise(0.0)
    )


def compute_causal_derivatives_features(
    bars_df: pl.DataFrame,
    z_window_bars: int = 168,  # 7 días en velas de 1h
    min_samples: int = 48,
    dvol_window_bars: int = 2160,  # 90 días en velas de 1h
    atr_window: int = 24,
) -> pl.DataFrame:
    """Calcula z-scores causales móviles para S1_LONG y S1_SHORT sin fuga futura.

    Requiere columnas mínimas:
    `symbol`, `close_ts_ms`, `open`, `high`, `low`, `close`,
    `sum_open_interest`, `funding_rate`, `sum_taker_ls_vol_ratio`.
    Opcional: `dvol_close`.
    """
    df = bars_df.sort(["symbol", "close_ts_ms"])

    prev_close = pl.col("close").shift(1).over("symbol")
    prev_oi = pl.col("sum_open_interest").shift(1).over("symbol")

    df = df.with_columns(
        [
            pl.when(prev_oi > 0)
            .then((pl.col("sum_open_interest") - prev_oi) / prev_oi)
            .otherwise(0.0)
            .alias("delta_oi_pct"),
            pl.max_horizontal(
                pl.col("high") - pl.col("low"),
                (pl.col("high") - prev_close).abs(),
                (pl.col("low") - prev_close).abs(),
            ).alias("_true_range"),
        ]
    )

    df = df.with_columns(
        [
            pl.col("_true_range").rolling_mean(window_size=atr_window, min_samples=12).over("symbol").alias("atr"),
            (pl.col("high") - pl.col("low")).alias("bar_range"),
        ]
    )

    # Absorción alcista (Long Reversal): cierre por encima de la mitad inferior tras barrido
    # Absorción bajista (Short Squeeze): cierre en la mitad inferior tras barrido alcista
    df = df.with_columns(
        [
            pl.when(pl.col("bar_range") > 1e-12)
            .then((pl.col("close") - pl.col("low")) / pl.col("bar_range"))
            .otherwise(0.5)
            .alias("close_pos_in_bar"),
            pl.when(pl.col("atr") > 1e-12)
            .then(pl.col("bar_range") / pl.col("atr"))
            .otherwise(1.0)
            .alias("range_atr_ratio"),
        ]
    )

    z_oi = _causal_zscore_expr("delta_oi_pct", z_window_bars, min_samples).over("symbol")
    z_fund = _causal_zscore_expr("funding_rate", z_window_bars, min_samples).over("symbol")
    z_taker = _causal_zscore_expr("sum_taker_ls_vol_ratio", z_window_bars, min_samples).over("symbol")

    exprs = [
        z_oi.alias("z_delta_oi"),
        z_fund.alias("z_funding"),
        z_taker.alias("z_taker_ratio"),
        (pl.col("close") / pl.col("close").shift(168).over("symbol") - 1.0).fill_null(0.0).alias("mom_168h"),
        (pl.col("close") / pl.col("close").shift(72).over("symbol") - 1.0).fill_null(0.0).alias("mom_72h"),
        (pl.col("close_pos_in_bar") >= 0.45).alias("absorption_long_ok"),
        (pl.col("close_pos_in_bar") <= 0.55).alias("absorption_short_ok"),
    ]

    if "dvol_close" in df.columns:
        dvol_rank = (
            pl.col("dvol_close")
            .rolling_rank(window_size=dvol_window_bars, min_samples=min_samples)
            .over("symbol")
            / pl.lit(float(dvol_window_bars))
        )
        # Usar rolling_quantile causal al 90% evita sesgo por tamaño de ventana parcial
        dvol_p90 = (
            pl.col("dvol_close")
            .rolling_quantile(quantile=0.90, interpolation="linear", window_size=dvol_window_bars, min_samples=min_samples)
            .over("symbol")
        )
        exprs.append((pl.col("dvol_close") > dvol_p90).fill_null(False).alias("dvol_high_regime"))
    else:
        exprs.append(pl.lit(False).alias("dvol_high_regime"))

    return df.with_columns(exprs).drop(["_true_range"])
