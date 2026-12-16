"""Factores cuantitativos multi-escala (4h + 1d + 7d + 30d) 100% causales para RL de portafolio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

SYMBOLS_4H: list[str] = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

QUANT_4H_FEATURE_COLS: list[str] = [
    # 4h short-scale (8)
    "ret_1b",
    "ret_2b",
    "ret_6b",
    "log_hl_range_4h",
    "close_pos_4h",
    "taker_buy_ratio_4h",
    "vol_z_42b",
    "oi_chg_6b",
    # 1d-7d medium-scale (14)
    "ret_18b",
    "ret_42b",
    "rvol_18b",
    "rvol_60b",
    "rvol_120b",
    "vol_ratio_10_20",
    "dist_sma120",
    "dd_from_180b_hi",
    "donchian_pos_180b",
    "oi_chg_42b",
    "fund_4h",
    "fund_42b_mean",
    "z_funding_180b",
    "z_taker_180b",
    # 14d-30d macro & vol (5)
    "ret_84b",
    "ret_180b",
    "dist_sma300",
    "vrp_dvol_rvol",
    "dvol_chg_42b",
    # Cross-Asset BTC Lead-Lag (3)
    "btc_ret_6b",
    "btc_ret_42b",
    "btc_lead_spread_6b",
]


def build_4h_quant_panel(hourly_pit_df: pl.DataFrame) -> pl.DataFrame:
    """Agrega barras horarias PIT a barras de 4h con 30 factores 100% causales."""
    d = hourly_pit_df.sort(["symbol", "close_ts_ms"]).with_columns(
        [
            (pl.col("close_ts_ms") // 14_400_000).alias("bar_4h_id"),
            pl.when(pl.col("funding_interval_hours") == 1)
            .then(pl.col("funding_rate").fill_null(0.0))
            .otherwise(pl.col("funding_rate").fill_null(0.0) / 8.0)
            .alias("_fund_1h"),
        ]
    )

    bars = (
        d.group_by(["symbol", "bar_4h_id"])
        .agg(
            [
                pl.col("open_ts_ms").first().alias("open_ts_ms"),
                pl.col("close_ts_ms").last().alias("close_ts_ms"),
                pl.col("open").first().alias("open"),
                pl.col("high").max().alias("high"),
                pl.col("low").min().alias("low"),
                pl.col("close").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.col("taker_buy_volume").sum().alias("taker_buy_volume"),
                pl.col("sum_open_interest").last().alias("oi_close"),
                pl.col("sum_taker_ls_vol_ratio").mean().alias("taker_ratio_mean"),
                pl.col("dvol_close").last().alias("dvol_close"),
                pl.col("usdc_usdt_price").last().alias("usdc_usdt_price"),
                pl.col("_fund_1h").sum().alias("fund_4h"),
            ]
        )
        .sort(["symbol", "bar_4h_id"])
    )

    # 1. Factores individuales por activo (estrictamente causales sobre <= t)
    bars = bars.with_columns(
        [
            (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("ret_1b"),
            (pl.col("close") / pl.col("close").shift(2).over("symbol") - 1.0).alias("ret_2b"),
            (pl.col("close") / pl.col("close").shift(6).over("symbol") - 1.0).alias("ret_6b"),
            (pl.col("close") / pl.col("close").shift(18).over("symbol") - 1.0).alias("ret_18b"),
            (pl.col("close") / pl.col("close").shift(42).over("symbol") - 1.0).alias("ret_42b"),
            (pl.col("close") / pl.col("close").shift(84).over("symbol") - 1.0).alias("ret_84b"),
            (pl.col("close") / pl.col("close").shift(180).over("symbol") - 1.0).alias("ret_180b"),
            pl.when((pl.col("low") > 1e-12) & (pl.col("high") >= pl.col("low")))
            .then((pl.col("high") / pl.col("low")).log())
            .otherwise(0.0)
            .alias("log_hl_range_4h"),
            pl.when((pl.col("high") - pl.col("low")) > 1e-12)
            .then((pl.col("close") - pl.col("low")) / (pl.col("high") - pl.col("low")))
            .otherwise(0.5)
            .alias("close_pos_4h"),
            pl.when(pl.col("volume") > 1e-9)
            .then((pl.col("taker_buy_volume") / pl.col("volume")).clip(0.0, 1.0))
            .otherwise(0.5)
            .alias("taker_buy_ratio_4h"),
            (
                pl.col("volume").clip(lower_bound=0.0).log1p()
                - pl.col("volume").clip(lower_bound=0.0).log1p().rolling_mean(42, min_samples=12).over("symbol")
            ).alias("vol_z_42b"),
            pl.when(pl.col("oi_close").shift(6).over("symbol") > 0.0)
            .then(pl.col("oi_close") / pl.col("oi_close").shift(6).over("symbol") - 1.0)
            .otherwise(0.0)
            .alias("oi_chg_6b"),
            pl.when(pl.col("oi_close").shift(42).over("symbol") > 0.0)
            .then(pl.col("oi_close") / pl.col("oi_close").shift(42).over("symbol") - 1.0)
            .otherwise(0.0)
            .alias("oi_chg_42b"),
            pl.col("close").rolling_mean(120, min_samples=30).over("symbol").alias("_sma120"),
            pl.col("close").rolling_mean(300, min_samples=60).over("symbol").alias("_sma300"),
            pl.col("high").rolling_max(180, min_samples=30).over("symbol").alias("_hi180"),
            pl.col("low").rolling_min(180, min_samples=30).over("symbol").alias("_lo180"),
            pl.col("fund_4h").rolling_mean(42, min_samples=12).over("symbol").alias("fund_42b_mean"),
            pl.col("fund_4h").rolling_mean(180, min_samples=30).over("symbol").alias("_fund_180b_m"),
            pl.col("fund_4h").rolling_std(180, min_samples=30).over("symbol").alias("_fund_180b_s"),
            pl.col("taker_ratio_mean").rolling_mean(180, min_samples=30).over("symbol").alias("_taker_180b_m"),
            pl.col("taker_ratio_mean").rolling_std(180, min_samples=30).over("symbol").alias("_taker_180b_s"),
        ]
    )

    ann_factor = float(np.sqrt(2190.0))  # 6 barras/dia * 365 dias
    bars = bars.with_columns(
        [
            (pl.col("ret_1b").rolling_std(18, min_samples=6).over("symbol") * ann_factor).alias("rvol_18b"),
            (pl.col("ret_1b").rolling_std(60, min_samples=15).over("symbol") * ann_factor).alias("rvol_60b"),
            (pl.col("ret_1b").rolling_std(120, min_samples=30).over("symbol") * ann_factor).alias("rvol_120b"),
            (pl.col("close") / pl.col("_sma120") - 1.0).alias("dist_sma120"),
            (pl.col("close") / pl.col("_sma300") - 1.0).alias("dist_sma300"),
            (pl.col("close") / pl.col("_hi180") - 1.0).alias("dd_from_180b_hi"),
            pl.when((pl.col("_hi180") - pl.col("_lo180")) > 1e-12)
            .then((pl.col("close") - pl.col("_lo180")) / (pl.col("_hi180") - pl.col("_lo180")))
            .otherwise(0.5)
            .alias("donchian_pos_180b"),
            pl.when(pl.col("_fund_180b_s") > 1e-12)
            .then((pl.col("fund_4h") - pl.col("_fund_180b_m")) / pl.col("_fund_180b_s"))
            .otherwise(0.0)
            .alias("z_funding_180b"),
            pl.when(pl.col("_taker_180b_s") > 1e-12)
            .then((pl.col("taker_ratio_mean") - pl.col("_taker_180b_m")) / pl.col("_taker_180b_s"))
            .otherwise(0.0)
            .alias("z_taker_180b"),
        ]
    )

    bars = bars.with_columns(
        [
            (pl.col("rvol_60b") / pl.col("rvol_120b").clip(lower_bound=0.05)).alias("vol_ratio_10_20"),
            ((pl.col("dvol_close").fill_null(60.0) / 100.0) - pl.col("rvol_120b")).alias("vrp_dvol_rvol"),
            pl.when(pl.col("dvol_close").shift(42).over("symbol") > 0.0)
            .then(pl.col("dvol_close") / pl.col("dvol_close").shift(42).over("symbol") - 1.0)
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("dvol_chg_42b"),
        ]
    )

    # 2. Cross-Asset BTC Lead-Lag (disponible en el mismo cierre de barra 4h t)
    btc_ref = bars.filter(pl.col("symbol") == "BTCUSDT").select(
        [
            "bar_4h_id",
            pl.col("ret_6b").alias("btc_ret_6b"),
            pl.col("ret_42b").alias("btc_ret_42b"),
        ]
    )
    panel = bars.join(btc_ref, on="bar_4h_id", how="left").sort(["symbol", "bar_4h_id"])
    panel = panel.with_columns(
        [
            (pl.col("btc_ret_6b") - pl.col("ret_6b")).alias("btc_lead_spread_6b"),
        ]
    )

    drop_tmp = [
        "_sma120",
        "_sma300",
        "_hi180",
        "_lo180",
        "_fund_180b_m",
        "_fund_180b_s",
        "_taker_180b_m",
        "_taker_180b_s",
    ]
    return panel.drop(drop_tmp)


def export_4h_tensors(
    panel_4h: pl.DataFrame,
    out_path: str | Path,
    symbols: list[str] | None = None,
    warmup_bars: int = 300,
) -> dict[str, object]:
    """Alinea exactamente los 3 activos por `bar_4h_id` y exporta tensores sin fuga a `.npz`."""
    syms = symbols or list(SYMBOLS_4H)
    filtered = panel_4h.filter(pl.col("symbol").is_in(syms))

    # Inner join por bar_4h_id presentes en los N activos
    common_ids_df = (
        filtered.group_by("bar_4h_id")
        .agg(pl.col("symbol").n_unique().alias("n_syms"))
        .filter(pl.col("n_syms") == len(syms))
        .select("bar_4h_id")
        .sort("bar_4h_id")
    )
    aligned = filtered.join(common_ids_df, on="bar_4h_id", how="inner").sort(["bar_4h_id", "symbol"])

    total_bars = aligned.select("bar_4h_id").n_unique()
    if total_bars <= warmup_bars + 10:
        raise ValueError(f"Barras insuficientes tras alineación: {total_bars}")

    # Construir tensores [T_raw, N, F]
    timestamps_list: list[np.ndarray] = []
    feat_list: list[np.ndarray] = []
    open_list: list[np.ndarray] = []
    close_list: list[np.ndarray] = []
    fund_list: list[np.ndarray] = []

    for sym in syms:
        sub = aligned.filter(pl.col("symbol") == sym).sort("bar_4h_id")
        timestamps_list.append(sub["close_ts_ms"].to_numpy())
        feat_list.append(sub.select(QUANT_4H_FEATURE_COLS).to_numpy().astype(np.float32))
        open_list.append(sub["open"].to_numpy().astype(np.float64))
        close_list.append(sub["close"].to_numpy().astype(np.float64))
        fund_list.append(sub["fund_4h"].to_numpy().astype(np.float64))

    # Verificar alineación idéntica de timestamps
    ts_ref = timestamps_list[0].astype(np.int64)
    for i in range(1, len(syms)):
        if not np.array_equal(ts_ref, timestamps_list[i].astype(np.int64)):
            raise AssertionError(f"Desalineación de close_ts_ms en {syms[i]}")

    features_raw = np.stack(feat_list, axis=1)  # [T_raw, N, F]
    opens_raw = np.stack(open_list, axis=1)  # [T_raw, N]
    closes_raw = np.stack(close_list, axis=1)  # [T_raw, N]
    funds_raw = np.stack(fund_list, axis=1)  # [T_raw, N]

    # Retorno ejecutable estricto t+1 Open -> t+2 Open y funding de la barra t+1
    exec_ret_all = opens_raw[2:] / np.maximum(opens_raw[1:-1], 1e-12) - 1.0
    exec_fund_all = funds_raw[1:-1]

    # Recortar warmup_bars al inicio y últimas 2 barras (por open[t+2])
    start = warmup_bars
    end = len(ts_ref) - 2
    if end <= start:
        raise ValueError(f"Rango válido vacío: start={start}, end={end}")

    timestamps_ms = ts_ref[start:end]
    features = np.nan_to_num(features_raw[start:end], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    exec_ret = np.nan_to_num(exec_ret_all[start:], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    exec_fund = np.nan_to_num(exec_fund_all[start:], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    close_prices = closes_raw[start:end].astype(np.float32)

    assert features.shape[0] == exec_ret.shape[0] == exec_fund.shape[0] == len(timestamps_ms)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        timestamps_ms=timestamps_ms,
        symbols=np.array(syms),
        feature_names=np.array(QUANT_4H_FEATURE_COLS),
        features=features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        close_prices=close_prices,
    )

    return {
        "path": str(out),
        "T": int(features.shape[0]),
        "N": int(features.shape[1]),
        "F": int(features.shape[2]),
        "min_ts_ms": int(timestamps_ms[0]),
        "max_ts_ms": int(timestamps_ms[-1]),
    }


def main() -> None:
    src = Path("data/processed/multi_asset_pit_2021_2026.parquet")
    out = Path("data/processed/panel_4h_tensors_2021_2026.npz")
    df = pl.read_parquet(src)
    panel = build_4h_quant_panel(df)
    summary = export_4h_tensors(panel, out)
    print(f"Exported 4h tensors: {summary}")


QUANT_4H_V2_FEATURE_COLS: list[str] = [
    *QUANT_4H_FEATURE_COLS,
    # 6 sensores tecnicos / flujo normalizados (0 precios absolutos)
    "vwap_dist_6b",
    "atr_norm_14b",
    "adx_norm_14b",
    "bb_width_norm_20b",
    "rsi_norm_30b",
    "obv_roc_20b",
    # 4 sensores adicionales de contexto BTC inyectados en todos los pares
    "btc_ret_1b",
    "btc_dist_sma120",
    "btc_dist_sma300",
    "btc_lead_spread_42b",
]


def build_4h_quant_panel_v2(hourly_pit_df: pl.DataFrame) -> pl.DataFrame:
    """Extiende build_4h_quant_panel con 6 sensores tecnicos normalizados y contexto BTC ampliado."""
    panel = build_4h_quant_panel(hourly_pit_df).sort(["symbol", "bar_4h_id"])

    prev_close = pl.col("close").shift(1).over("symbol").fill_null(pl.col("open"))
    hl = (pl.col("high") - pl.col("low")).clip(lower_bound=0.0)
    hc = (pl.col("high") - prev_close).abs()
    lc = (pl.col("low") - prev_close).abs()
    tr_expr = pl.max_horizontal(hl, hc, lc)

    up_move = pl.col("high") - pl.col("high").shift(1).over("symbol")
    down_move = pl.col("low").shift(1).over("symbol") - pl.col("low")
    plus_dm = pl.when((up_move > down_move) & (up_move > 0.0)).then(up_move).otherwise(0.0)
    minus_dm = pl.when((down_move > up_move) & (down_move > 0.0)).then(down_move).otherwise(0.0)

    diff_c = pl.col("close") - prev_close
    gain_c = diff_c.clip(lower_bound=0.0)
    loss_c = (-diff_c).clip(lower_bound=0.0)
    signed_vol = (
        pl.when(diff_c > 0.0)
        .then(pl.col("volume"))
        .when(diff_c < 0.0)
        .then(-pl.col("volume"))
        .otherwise(0.0)
    )

    panel = panel.with_columns(
        [
            (pl.col("close") * pl.col("volume")).rolling_sum(6, min_samples=1).over("symbol").alias("_pv_6b"),
            pl.col("volume").rolling_sum(6, min_samples=1).over("symbol").alias("_v_6b"),
            tr_expr.rolling_mean(14, min_samples=4).over("symbol").alias("_tr_14b"),
            plus_dm.rolling_mean(14, min_samples=4).over("symbol").alias("_pdm_14b"),
            minus_dm.rolling_mean(14, min_samples=4).over("symbol").alias("_mdm_14b"),
            pl.col("close").rolling_std(20, min_samples=5).over("symbol").alias("_std_20b"),
            pl.col("close").rolling_mean(20, min_samples=5).over("symbol").alias("_sma_20b"),
            gain_c.rolling_mean(30, min_samples=6).over("symbol").alias("_rsi_gain"),
            loss_c.rolling_mean(30, min_samples=6).over("symbol").alias("_rsi_loss"),
            signed_vol.rolling_sum(20, min_samples=5).over("symbol").alias("_obv_num"),
            pl.col("volume").rolling_sum(20, min_samples=5).over("symbol").alias("_obv_den"),
        ]
    )

    panel = panel.with_columns(
        [
            pl.when(pl.col("_v_6b") > 1e-9)
            .then(pl.col("close") / (pl.col("_pv_6b") / pl.col("_v_6b")).clip(lower_bound=1e-9) - 1.0)
            .otherwise(0.0)
            .alias("vwap_dist_6b"),
            (pl.col("_tr_14b") / pl.col("close").clip(lower_bound=1e-9)).alias("atr_norm_14b"),
            pl.when((pl.col("_pdm_14b") + pl.col("_mdm_14b")) > 1e-12)
            .then((pl.col("_pdm_14b") - pl.col("_mdm_14b")).abs() / (pl.col("_pdm_14b") + pl.col("_mdm_14b")))
            .otherwise(0.0)
            .alias("_dx_14b"),
            pl.when(pl.col("_sma_20b") > 1e-9)
            .then((4.0 * pl.col("_std_20b")) / pl.col("_sma_20b"))
            .otherwise(0.0)
            .alias("bb_width_norm_20b"),
            pl.when((pl.col("_rsi_gain") + pl.col("_rsi_loss")) > 1e-12)
            .then((pl.col("_rsi_gain") / (pl.col("_rsi_gain") + pl.col("_rsi_loss"))).clip(0.0, 1.0))
            .otherwise(0.5)
            .alias("rsi_norm_30b"),
            pl.when(pl.col("_obv_den") > 1e-9)
            .then((5.0 * pl.col("_obv_num") / pl.col("_obv_den")).clip(-5.0, 5.0))
            .otherwise(0.0)
            .alias("obv_roc_20b"),
        ]
    )

    panel = panel.with_columns(
        pl.col("_dx_14b").rolling_mean(14, min_samples=4).over("symbol").clip(0.0, 1.0).alias("adx_norm_14b")
    )

    # Inyectar contexto completo de BTC en todas las filas por bar_4h_id
    btc_ctx = panel.filter(pl.col("symbol") == "BTCUSDT").select(
        [
            "bar_4h_id",
            pl.col("ret_1b").alias("btc_ret_1b"),
            pl.col("dist_sma120").alias("btc_dist_sma120"),
            pl.col("dist_sma300").alias("btc_dist_sma300"),
        ]
    )
    panel = panel.join(btc_ctx, on="bar_4h_id", how="left").sort(["symbol", "bar_4h_id"])
    panel = panel.with_columns(
        (pl.col("btc_ret_42b") - pl.col("ret_42b")).alias("btc_lead_spread_42b")
    )

    drop_cols = [
        "_pv_6b",
        "_v_6b",
        "_tr_14b",
        "_pdm_14b",
        "_mdm_14b",
        "_std_20b",
        "_sma_20b",
        "_rsi_gain",
        "_rsi_loss",
        "_obv_num",
        "_obv_den",
        "_dx_14b",
    ]
    return panel.drop(drop_cols)


def export_4h_tensors_v2(
    panel_4h_v2: pl.DataFrame,
    out_path: str | Path,
    symbols: list[str] | None = None,
    warmup_bars: int = 300,
) -> dict[str, object]:
    """Exporta tensores v2 [T, N, 40] + targets auxiliares causales para Train-only."""
    syms = symbols or list(SYMBOLS_4H)
    filtered = panel_4h_v2.filter(pl.col("symbol").is_in(syms))

    common_ids_df = (
        filtered.group_by("bar_4h_id")
        .agg(pl.col("symbol").n_unique().alias("n_syms"))
        .filter(pl.col("n_syms") == len(syms))
        .select("bar_4h_id")
        .sort("bar_4h_id")
    )
    aligned = filtered.join(common_ids_df, on="bar_4h_id", how="inner").sort(["bar_4h_id", "symbol"])

    total_bars = aligned.select("bar_4h_id").n_unique()
    if total_bars <= warmup_bars + 25:
        raise ValueError(f"Barras insuficientes tras alineación v2: {total_bars}")

    timestamps_list: list[np.ndarray] = []
    feat_list: list[np.ndarray] = []
    open_list: list[np.ndarray] = []
    close_list: list[np.ndarray] = []
    fund_list: list[np.ndarray] = []

    for sym in syms:
        sub = aligned.filter(pl.col("symbol") == sym).sort("bar_4h_id")
        timestamps_list.append(sub["close_ts_ms"].to_numpy())
        feat_list.append(sub.select(QUANT_4H_V2_FEATURE_COLS).to_numpy().astype(np.float32))
        open_list.append(sub["open"].to_numpy().astype(np.float64))
        close_list.append(sub["close"].to_numpy().astype(np.float64))
        fund_list.append(sub["fund_4h"].to_numpy().astype(np.float64))

    ts_ref = timestamps_list[0].astype(np.int64)
    for i in range(1, len(syms)):
        if not np.array_equal(ts_ref, timestamps_list[i].astype(np.int64)):
            raise AssertionError(f"Desalineación de close_ts_ms en {syms[i]}")

    features_raw = np.stack(feat_list, axis=1)  # [T_raw, N, 40]
    opens_raw = np.stack(open_list, axis=1)  # [T_raw, N]
    closes_raw = np.stack(close_list, axis=1)
    funds_raw = np.stack(fund_list, axis=1)

    exec_ret_all = opens_raw[2:] / np.maximum(opens_raw[1:-1], 1e-12) - 1.0
    exec_fund_all = funds_raw[1:-1]

    start = warmup_bars
    end = len(ts_ref) - 19  # open[t+19] necesario para aux_ret_18b
    if end <= start:
        raise ValueError(f"Rango v2 vacío: start={start}, end={end}")

    t_valid = end - start
    n_syms = len(syms)
    aux_ret_6b = np.zeros((t_valid, n_syms), dtype=np.float32)
    aux_ret_18b = np.zeros((t_valid, n_syms), dtype=np.float32)
    aux_vol_18b = np.zeros((t_valid, n_syms), dtype=np.float32)

    for idx_out, t in enumerate(range(start, end)):
        o_entry = np.maximum(opens_raw[t + 1], 1e-12)
        aux_ret_6b[idx_out] = (opens_raw[t + 7] / o_entry - 1.0).astype(np.float32)
        aux_ret_18b[idx_out] = (opens_raw[t + 19] / o_entry - 1.0).astype(np.float32)
        aux_vol_18b[idx_out] = np.std(exec_ret_all[t : t + 18], axis=0).astype(np.float32)

    timestamps_ms = ts_ref[start:end]
    features = np.nan_to_num(features_raw[start:end], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    exec_ret = np.nan_to_num(exec_ret_all[start:end], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    exec_fund = np.nan_to_num(exec_fund_all[start:end], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    close_prices = closes_raw[start:end].astype(np.float32)
    aux_ret_6b = np.nan_to_num(aux_ret_6b, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    aux_ret_18b = np.nan_to_num(aux_ret_18b, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    aux_vol_18b = np.nan_to_num(aux_vol_18b, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        timestamps_ms=timestamps_ms,
        symbols=np.array(syms),
        feature_names=np.array(QUANT_4H_V2_FEATURE_COLS),
        features=features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        close_prices=close_prices,
        aux_ret_6b=aux_ret_6b,
        aux_ret_18b=aux_ret_18b,
        aux_vol_18b=aux_vol_18b,
    )

    return {
        "path": str(out),
        "T": int(features.shape[0]),
        "N": int(features.shape[1]),
        "F": int(features.shape[2]),
        "min_ts_ms": int(timestamps_ms[0]),
        "max_ts_ms": int(timestamps_ms[-1]),
    }


if __name__ == "__main__":
    import sys

    if "--v2" in sys.argv:
        df = pl.read_parquet("data/processed/multi_asset_pit_2021_2026.parquet")
        panel = build_4h_quant_panel_v2(df)
        summary = export_4h_tensors_v2(panel, "data/processed/panel_4h_v2_tensors_2021_2026.npz")
        print(f"Exported 4h v2 tensors: {summary}")
    else:
        main()
