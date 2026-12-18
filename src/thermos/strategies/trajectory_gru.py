"""Modelo Secuencial 1D-CNN + GRU sobre trayectorias desde t=0 (Lanzamientos 60d)."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
import torch.nn as nn

TRAJ_FEATURE_COLS: list[str] = [
    "log_rel_p0",
    "age_norm",
    "dd_from_ath",
    "ret_from_atl",
    "ret_1h",
    "ret_4h",
    "ret_12h",
    "ret_24h",
    "dist_sma24",
    "dist_sma72",
    "atr_1h_norm",
    "log_vol_vs_d1",
    "taker_buy_ratio_1h",
    "taker_delta_ema6",
    "vol_price_div",
    "funding_scaled",
    "btc_ret_24h",
    "btc_dist_sma120_1h",
]


def build_trajectory_features_1h(
    df_1h: pl.DataFrame,
    df_btc: pl.DataFrame,
    df_fund: pl.DataFrame,
    manifest: list[dict],
) -> pl.DataFrame:
    """Construye 18 features secuenciales 100% causales ancladas a P0 y V_d1 del lanzamiento."""
    onboard_df = pl.DataFrame(
        {
            "symbol": [m["symbol"] for m in manifest],
            "onboard_ms": [int(m["onboard_ms"]) for m in manifest],
        }
    )
    # Precio de apertura P0 (primera vela) y volumen medio del Día 1 (primeras 24h)
    p0_df = (
        df_1h.sort(["symbol", "open_ts_ms"])
        .group_by("symbol")
        .agg(
            [
                pl.col("open").first().alias("p0"),
                pl.col("volume").head(24).mean().alias("v_d1"),
            ]
        )
    )
    btc = (
        df_btc.sort("open_ts_ms")
        .with_columns(
            [
                (pl.col("close") / pl.col("close").shift(24) - 1.0).fill_null(0.0).alias("btc_ret_24h"),
                (pl.col("close") / pl.col("close").rolling_mean(120, min_samples=24) - 1.0)
                .fill_null(0.0)
                .alias("btc_dist_sma120_1h"),
            ]
        )
        .select(["open_ts_ms", "btc_ret_24h", "btc_dist_sma120_1h"])
    )

    d = (
        df_1h.join(onboard_df, on="symbol", how="inner")
        .join(p0_df, on="symbol", how="inner")
        .sort(["symbol", "open_ts_ms"])
        .join_asof(
            df_fund.sort(["symbol", "ts_ms"]),
            left_on="open_ts_ms",
            right_on="ts_ms",
            by="symbol",
            strategy="backward",
        )
        .sort("open_ts_ms")
        .join_asof(btc, on="open_ts_ms", strategy="backward")
        .sort(["symbol", "open_ts_ms"])
    )

    d = d.with_columns(pl.col("close").shift(1).over("symbol").fill_null(pl.col("open")).alias("_prev_c"))
    tr = pl.max_horizontal(
        (pl.col("high") - pl.col("low")).clip(lower_bound=0.0),
        (pl.col("high") - pl.col("_prev_c")).abs(),
        (pl.col("low") - pl.col("_prev_c")).abs(),
    )
    tbr = (
        pl.when(pl.col("volume") > 1e-9)
        .then((pl.col("taker_buy_volume") / pl.col("volume")).clip(0.0, 1.0))
        .otherwise(0.5)
    )
    d = d.with_columns([tr.alias("_tr"), tbr.alias("taker_buy_ratio_1h")])
    ret_4h_expr = (pl.col("close") / pl.col("close").shift(4).over("symbol") - 1.0).fill_null(0.0)

    d = d.with_columns(
        [
            ((pl.col("open_ts_ms") - pl.col("onboard_ms")) / 3_600_000.0).alias("hours_since_listing"),
            (pl.col("close") / pl.col("p0").clip(lower_bound=1e-9)).log().clip(-3.0, 3.0).alias("log_rel_p0"),
            (((pl.col("open_ts_ms") - pl.col("onboard_ms")) / 3_600_000.0) / 1440.0).clip(0.0, 1.0).alias("age_norm"),
            (pl.col("close") / pl.col("high").cum_max().over("symbol") - 1.0).fill_null(0.0).alias("dd_from_ath"),
            (pl.col("close") / pl.col("low").cum_min().over("symbol") - 1.0).fill_null(0.0).clip(0.0, 10.0).alias("ret_from_atl"),
            (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).fill_null(0.0).clip(-0.5, 0.5).alias("ret_1h"),
            ret_4h_expr.clip(-0.8, 0.8).alias("ret_4h"),
            (pl.col("close") / pl.col("close").shift(12).over("symbol") - 1.0).fill_null(0.0).clip(-1.0, 1.5).alias("ret_12h"),
            (pl.col("close") / pl.col("close").shift(24).over("symbol") - 1.0).fill_null(0.0).clip(-1.0, 2.0).alias("ret_24h"),
            (pl.col("close") / pl.col("close").rolling_mean(24, min_samples=6).over("symbol") - 1.0).fill_null(0.0).clip(-0.8, 1.5).alias("dist_sma24"),
            (pl.col("close") / pl.col("close").rolling_mean(72, min_samples=12).over("symbol") - 1.0).fill_null(0.0).clip(-0.8, 1.5).alias("dist_sma72"),
            (pl.col("_tr").rolling_mean(14, min_samples=4).over("symbol") / pl.col("close").clip(lower_bound=1e-9)).fill_null(0.02).clip(0.0, 0.30).alias("atr_1h_norm"),
            (pl.col("volume") / pl.col("v_d1").clip(lower_bound=1e-9)).log1p().clip(0.0, 4.0).alias("log_vol_vs_d1"),
            (2.0 * pl.col("taker_buy_ratio_1h") - 1.0).rolling_mean(6, min_samples=1).over("symbol").alias("taker_delta_ema6"),
            (ret_4h_expr.sign() * (pl.col("taker_buy_ratio_1h") - 0.5)).alias("vol_price_div"),
            (pl.col("funding_rate").fill_null(0.0) * 1000.0).clip(-5.0, 5.0).alias("funding_scaled"),
            pl.col("btc_ret_24h").fill_null(0.0).clip(-0.5, 0.5),
            pl.col("btc_dist_sma120_1h").fill_null(0.0).clip(-0.8, 0.8),
        ]
    )
    return d.drop(["_prev_c", "_tr"])


class TrajectoryGRU(nn.Module):
    """Red 1D-CNN + GRU sobre secuencias [B, L, 18] para clasificar [CASH, LONG, SHORT]."""

    def __init__(self, n_features: int = 18, cnn_dim: int = 48, gru_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, cnn_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(cnn_dim)
        self.gru = nn.GRU(cnn_dim, gru_dim, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(gru_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        out, _ = self.gru(h)
        return self.head(out[:, -1, :])
