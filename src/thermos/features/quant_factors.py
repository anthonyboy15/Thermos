"""Factores cuantitativos causales respaldados por literatura cripto (Liu-Tsyvinski-Wu, BTC Lead-Lag, VRP)."""

from __future__ import annotations

import numpy as np
import polars as pl


def build_daily_quant_panel(hourly_pit_df: pl.DataFrame) -> pl.DataFrame:
    """Agrega barras horarias PIT a panel diario (00:00 UTC) con factores 100% causales.

    Incluye:
    - Momentum multi-horizonte (1d, 3d, 7d, 14d, 30d) y distancia a SMA20/SMA50
    - Volatilidad realizada (10d, 20d) y Variance Risk Premium (DVOL - RVol_20d)
    - Posicionamiento en derivados (ΔOI 1d/7d, Funding 1d/7d z-score, Taker Ratio z-score)
    - Cross-Asset BTC Lead-Lag (retornos pasados de BTC, fuerza relativa Asset/BTC y spread residual)
    """
    d = hourly_pit_df.sort(["symbol", "close_ts_ms"]).with_columns(
        [
            (pl.col("close_ts_ms") // 86_400_000).alias("day_id"),
            pl.when(pl.col("funding_interval_hours") == 1)
            .then(pl.col("funding_rate").fill_null(0.0))
            .otherwise(pl.col("funding_rate").fill_null(0.0) / 8.0)
            .alias("_fund_1h"),
        ]
    )

    daily = (
        d.group_by(["symbol", "day_id"])
        .agg(
            [
                pl.col("open_ts_ms").first().alias("open_ts_ms"),
                pl.col("close_ts_ms").last().alias("close_ts_ms"),
                pl.col("open").first().alias("open"),
                pl.col("high").max().alias("high"),
                pl.col("low").min().alias("low"),
                pl.col("close").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.col("sum_open_interest").last().alias("oi_close"),
                pl.col("sum_taker_ls_vol_ratio").mean().alias("taker_ratio_mean"),
                pl.col("dvol_close").last().alias("dvol_close"),
                pl.col("usdc_usdt_price").last().alias("usdc_usdt_price"),
                pl.col("_fund_1h").sum().alias("daily_funding"),
            ]
        )
        .sort(["symbol", "day_id"])
    )

    # Factores individuales por activo (100% causales)
    daily = daily.with_columns(
        [
            (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("ret_1d"),
            (pl.col("close") / pl.col("close").shift(3).over("symbol") - 1.0).alias("ret_3d"),
            (pl.col("close") / pl.col("close").shift(7).over("symbol") - 1.0).alias("ret_7d"),
            (pl.col("close") / pl.col("close").shift(14).over("symbol") - 1.0).alias("ret_14d"),
            (pl.col("close") / pl.col("close").shift(30).over("symbol") - 1.0).alias("ret_30d"),
            pl.col("close").rolling_mean(20, min_samples=10).over("symbol").alias("_sma20"),
            pl.col("close").rolling_mean(50, min_samples=20).over("symbol").alias("_sma50"),
            pl.col("high").rolling_max(30, min_samples=10).over("symbol").alias("_hi30"),
            pl.col("low").rolling_min(30, min_samples=10).over("symbol").alias("_lo30"),
            pl.when(pl.col("oi_close").shift(1).over("symbol") > 0)
            .then(pl.col("oi_close") / pl.col("oi_close").shift(1).over("symbol") - 1.0)
            .otherwise(0.0)
            .alias("oi_chg_1d"),
            pl.when(pl.col("oi_close").shift(7).over("symbol") > 0)
            .then(pl.col("oi_close") / pl.col("oi_close").shift(7).over("symbol") - 1.0)
            .otherwise(0.0)
            .alias("oi_chg_7d"),
            pl.col("daily_funding").rolling_mean(7, min_samples=3).over("symbol").alias("fund_7d_mean"),
            pl.col("daily_funding").rolling_mean(30, min_samples=10).over("symbol").alias("_fund_30d_m"),
            pl.col("daily_funding").rolling_std(30, min_samples=10).over("symbol").alias("_fund_30d_s"),
            pl.col("taker_ratio_mean").rolling_mean(30, min_samples=10).over("symbol").alias("_taker_30d_m"),
            pl.col("taker_ratio_mean").rolling_std(30, min_samples=10).over("symbol").alias("_taker_30d_s"),
            (pl.col("volume").log1p() - pl.col("volume").log1p().rolling_mean(20, min_samples=10).over("symbol")).alias("vol_z_20d"),
        ]
    )

    daily = daily.with_columns(
        [
            (pl.col("ret_1d").rolling_std(10, min_samples=5).over("symbol") * np.sqrt(365.0)).alias("rvol_10d"),
            (pl.col("ret_1d").rolling_std(20, min_samples=10).over("symbol") * np.sqrt(365.0)).alias("rvol_20d"),
            (pl.col("close") / pl.col("_sma20") - 1.0).alias("dist_sma20"),
            (pl.col("close") / pl.col("_sma50") - 1.0).alias("dist_sma50"),
            (pl.col("close") / pl.col("_hi30") - 1.0).alias("dd_from_30d_hi"),
            pl.when((pl.col("_hi30") - pl.col("_lo30")) > 1e-12)
            .then((pl.col("close") - pl.col("_lo30")) / (pl.col("_hi30") - pl.col("_lo30")))
            .otherwise(0.5)
            .alias("donchian_pos_30d"),
            pl.when(pl.col("_fund_30d_s") > 1e-12)
            .then((pl.col("daily_funding") - pl.col("_fund_30d_m")) / pl.col("_fund_30d_s"))
            .otherwise(0.0)
            .alias("z_funding_30d"),
            pl.when(pl.col("_taker_30d_s") > 1e-12)
            .then((pl.col("taker_ratio_mean") - pl.col("_taker_30d_m")) / pl.col("_taker_30d_s"))
            .otherwise(0.0)
            .alias("z_taker_30d"),
        ]
    )

    # Variance Risk Premium (DVOL en % anualizado / 100 - Realized Vol 20d)
    daily = daily.with_columns(
        [
            ((pl.col("dvol_close").fill_null(60.0) / 100.0) - pl.col("rvol_20d")).alias("vrp_dvol_rvol"),
            pl.when(pl.col("dvol_close").shift(7).over("symbol") > 0)
            .then(pl.col("dvol_close") / pl.col("dvol_close").shift(7).over("symbol") - 1.0)
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("dvol_chg_7d"),
            (pl.col("rvol_10d") / pl.col("rvol_20d").clip(lower_bound=0.05)).alias("vol_ratio_10_20"),
        ]
    )

    # Cross-Asset BTC Lead-Lag (disponible en el mismo cierre t para predecir t+1)
    btc_ref = daily.filter(pl.col("symbol") == "BTCUSDT").select(
        [
            "day_id",
            pl.col("ret_1d").alias("btc_ret_1d"),
            pl.col("ret_3d").alias("btc_ret_3d"),
            pl.col("ret_7d").alias("btc_ret_7d"),
            pl.col("ret_14d").alias("btc_ret_14d"),
            pl.col("dist_sma20").alias("btc_dist_sma20"),
            pl.col("dist_sma50").alias("btc_dist_sma50"),
            pl.col("rvol_20d").alias("btc_rvol_20d"),
            pl.col("dvol_close").alias("btc_dvol_close"),
        ]
    )

    panel = daily.join(btc_ref, on="day_id", how="left").sort(["symbol", "day_id"])
    panel = panel.with_columns(
        [
            (pl.col("btc_ret_1d") - pl.col("ret_1d")).alias("btc_lead_spread_1d"),
            (pl.col("btc_ret_3d") - pl.col("ret_3d")).alias("btc_lead_spread_3d"),
            (pl.col("btc_ret_7d") - pl.col("ret_7d")).alias("btc_lead_spread_7d"),
        ]
    )

    drop_tmp = ["_sma20", "_sma50", "_hi30", "_lo30", "_fund_30d_m", "_fund_30d_s", "_taker_30d_m", "_taker_30d_s"]
    return panel.drop(drop_tmp)


QUANT_FEATURE_COLS: list[str] = [
    "ret_1d",
    "ret_3d",
    "ret_7d",
    "ret_14d",
    "ret_30d",
    "dist_sma20",
    "dist_sma50",
    "dd_from_30d_hi",
    "donchian_pos_30d",
    "rvol_10d",
    "rvol_20d",
    "vol_ratio_10_20",
    "vrp_dvol_rvol",
    "dvol_chg_7d",
    "oi_chg_1d",
    "oi_chg_7d",
    "fund_7d_mean",
    "z_funding_30d",
    "z_taker_30d",
    "vol_z_20d",
    "btc_ret_1d",
    "btc_ret_3d",
    "btc_ret_7d",
    "btc_ret_14d",
    "btc_dist_sma20",
    "btc_dist_sma50",
    "btc_lead_spread_1d",
    "btc_lead_spread_3d",
    "btc_lead_spread_7d",
]
