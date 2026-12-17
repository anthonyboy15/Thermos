"""Features narrativas zero-shot (GDELT V2Tone/GCAM + FinBERT pre-2020) ortogonalizadas vs Atención."""

from __future__ import annotations

import polars as pl


def compute_causal_narrative_features(
    bars_df: pl.DataFrame,
    z_window_bars: int = 168,
    min_samples: int = 48,
) -> pl.DataFrame:
    """Calcula sentimiento factual/emocional ortogonalizado contra atención retail causalmente.

    Implementa Cookson et al. (JFE 2024): separa tono/sentimiento de picos de atención.
    """
    df = bars_df.sort(["symbol", "close_ts_ms"])

    for col, default in [
        ("gdelt_v2tone_mean", 0.0),
        ("gdelt_gcam_anxiety", 0.0),
        ("finbert_net_polarity", 0.0),
        ("gdelt_doc_count", 0.0),
        ("wiki_views", 0.0),
        ("fng_value", 50.0),
    ]:
        if col not in df.columns:
            df = df.with_columns(pl.lit(default).alias(col))

    df = df.with_columns(
        [
            pl.col("gdelt_doc_count").fill_null(0.0).log1p().alias("_log_gdelt_vol"),
            pl.col("wiki_views").fill_null(0.0).log1p().alias("_log_wiki_views"),
            (
                0.5 * pl.col("gdelt_v2tone_mean").fill_null(0.0)
                + 5.0 * pl.col("finbert_net_polarity").fill_null(0.0)
                + (pl.col("fng_value").fill_null(50.0) - 50.0) / 25.0
            ).alias("_raw_tone_mix"),
        ]
    )

    def _z(col: str) -> pl.Expr:
        m = pl.col(col).rolling_mean(window_size=z_window_bars, min_samples=min_samples).over("symbol")
        s = pl.col(col).rolling_std(window_size=z_window_bars, min_samples=min_samples).over("symbol")
        return pl.when(s > 1e-12).then((pl.col(col) - m) / s).otherwise(0.0)

    df = df.with_columns(
        [
            (0.5 * _z("_log_gdelt_vol") + 0.5 * _z("_log_wiki_views")).alias("z_attention"),
            _z("_raw_tone_mix").alias("z_sentiment_raw"),
            _z("gdelt_gcam_anxiety").fill_null(0.0).alias("z_gcam_anxiety"),
        ]
    )

    # Ortogonalización causal simple (correlación móvil pasada beta = cov(S, A) / var(A))
    cov_sa = (
        pl.rolling_cov(
            pl.col("z_sentiment_raw"),
            pl.col("z_attention"),
            window_size=z_window_bars,
            min_samples=min_samples,
        )
        .over("symbol")
        .fill_null(0.0)
    )
    var_a = (
        pl.col("z_attention")
        .rolling_var(window_size=z_window_bars, min_samples=min_samples)
        .over("symbol")
        .fill_null(1.0)
    )

    df = df.with_columns(
        pl.when(var_a > 1e-9)
        .then(pl.col("z_sentiment_raw") - (cov_sa / var_a).clip(-2.0, 2.0) * pl.col("z_attention"))
        .otherwise(pl.col("z_sentiment_raw"))
        .alias("z_sentiment_ortho")
    )

    return df.drop(["_log_gdelt_vol", "_log_wiki_views", "_raw_tone_mix"])
