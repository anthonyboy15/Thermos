"""Inferencia en vivo 100% fiel: QR-SAC v3 (5 seeds) + LightGBM Priors + Bloque 2 (SHIELD_B_B2_ALL) + 15m."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import torch

from thermos.data_contract.collectors_whales_macro import compute_macro_event_blackout_mask
from thermos.features.quant_factors_4h import QUANT_4H_V2_FEATURE_COLS, build_4h_quant_panel_v2
from thermos.rl.qrsac_v3 import META_BASE_FEATURE_NAMES, AsymmetricLeverageActor, clip_asymmetric_weights
from thermos.signals.portfolio_fusion import Block1RiskConfig, apply_vol_target_and_dd_brake
from thermos.strategies.regime_orchestrator import (
    compute_bear_specialist_weights_np,
    compute_regime_probabilities_np,
)

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
FNG_API_URL = "https://api.alternative.me/fng/?limit=1"
FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=15d&interval=1d"
OKX_TAKER_VOL_URL = "https://www.okx.com/api/v5/rubik/stat/taker-volume"
OKX_OI_VOL_URL = "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume"
COIN_TO_SYMBOL = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"}


def fetch_live_15m_tactical_snapshot(timeout: float = 10.0) -> dict[str, dict[str, float]]:
    """Obtiene últimas 20 velas 15m de Hyperliquid: high/low de última vela cerrada, ATR_15m(14) y vol_imb."""
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - 24 * 900_000
    out: dict[str, dict[str, float]] = {}
    with httpx.Client(timeout=timeout) as cli:
        for coin in ("BTC", "ETH", "SOL"):
            try:
                r = cli.post(
                    HYPERLIQUID_INFO_URL,
                    json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "15m", "startTime": start_ms, "endTime": now_ms}},
                )
                r.raise_for_status()
                candles = r.json()
                if not candles:
                    continue
                trs: list[float] = []
                for idx in range(1, len(candles)):
                    h = float(candles[idx]["h"])
                    l = float(candles[idx]["l"])
                    pc = float(candles[idx - 1]["c"])
                    trs.append(max(h - l, abs(h - pc), abs(l - pc)))
                atr_15m = float(np.mean(trs[-14:])) if trs else 0.0
                # Última vela cerrada (penúltima si la última aún está abierta)
                last_c = candles[-2] if len(candles) >= 2 else candles[-1]
                o, h, l, c = float(last_c["o"]), float(last_c["h"]), float(last_c["l"]), float(last_c["c"])
                vol_imb = float(np.clip((c - o) / max(h - l, 1e-9), -1.0, 1.0))
                out[coin] = {
                    "open_15m": o,
                    "high_15m": h,
                    "low_15m": l,
                    "close_15m": c,
                    "atr_15m": round(atr_15m, 6),
                    "vol_imb_15m": round(vol_imb, 4),
                }
            except Exception:
                continue
    return out


def fetch_live_block2_context(now_ts_ms: int | None = None, timeout: float = 8.0) -> dict[str, Any]:
    """Descarga sensores del Bloque 2 ($0/mes): Fear & Greed, ETFs/Macro (IBIT/QQQ/DXY) y Blackout USD."""
    ts_ms = now_ts_ms or int(time.time() * 1000)
    fng_val = 50.0
    rets_5d: dict[str, float] = {"IBIT": 0.0, "QQQ": 0.0, "DX-Y.NYB": 0.0}
    blackout = False

    with httpx.Client(timeout=timeout, headers={"User-Agent": "THERMOS/1.0"}) as cli:
        try:
            r = cli.get(FNG_API_URL)
            if r.status_code == 200:
                fng_val = float(r.json()["data"][0]["value"])
        except Exception:
            pass

        for ticker in ("IBIT", "QQQ", "DX-Y.NYB"):
            try:
                r = cli.get(YAHOO_CHART_URL.format(ticker=ticker))
                if r.status_code == 200:
                    closes = [
                        float(x)
                        for x in r.json()["chart"]["result"][0]["indicators"]["quote"][0]["close"]
                        if x is not None
                    ]
                    if len(closes) >= 6 and closes[-6] > 0:
                        rets_5d[ticker] = (closes[-1] / closes[-6]) - 1.0
            except Exception:
                pass

        try:
            r = cli.get(FF_CALENDAR_URL)
            if r.status_code == 200:
                ff_events = r.json()
                if isinstance(ff_events, list):
                    blackout = bool(compute_macro_event_blackout_mask([ts_ms], ff_events)[0])
        except Exception:
            pass

    macro_risk_on = float(np.clip(0.5 * rets_5d["IBIT"] + 0.5 * rets_5d["QQQ"] - 0.5 * rets_5d["DX-Y.NYB"], -0.25, 0.25))
    return {
        "fng_value": round(fng_val, 1),
        "ibit_ret_5d": round(rets_5d["IBIT"], 4),
        "qqq_ret_5d": round(rets_5d["QQQ"], 4),
        "dxy_ret_5d": round(rets_5d["DX-Y.NYB"], 4),
        "macro_risk_on_score": round(macro_risk_on, 4),
        "macro_blackout": blackout,
    }


def fetch_live_hourly_pit_df(hours_back: int = 1360, timeout: float = 15.0) -> pl.DataFrame:
    """Descarga ~56 días de velas 1h y funding 1h desde Hyperliquid /info + DVOL Deribit (100% US-friendly)."""
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - int(hours_back) * 3_600_000
    rows: list[dict[str, Any]] = []

    with httpx.Client(timeout=timeout) as cli:
        dvol_map: dict[tuple[str, int], float] = {}
        for cur in ("BTC", "ETH"):
            try:
                r = cli.get(
                    DERIBIT_DVOL_URL,
                    params={
                        "currency": cur,
                        "start_timestamp": start_ms,
                        "end_timestamp": now_ms,
                        "resolution": "3600",
                    },
                )
                if r.status_code == 200:
                    for item in r.json().get("result", {}).get("data", []):
                        ts_h = (int(item[0]) // 3_600_000) * 3_600_000
                        dvol_map[(cur, ts_h)] = float(item[4])
            except Exception:
                pass

        for coin, sym in COIN_TO_SYMBOL.items():
            c_resp = cli.post(
                HYPERLIQUID_INFO_URL,
                json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": now_ms}},
            )
            c_resp.raise_for_status()
            candles = c_resp.json()

            # OKX Taker Buy/Sell Volume 1H real + Open Interest 1H real (100% US-friendly)
            taker_ratio_by_hour: dict[int, float] = {}
            oi_by_hour: dict[int, float] = {}
            try:
                tr = cli.get(OKX_TAKER_VOL_URL, params={"ccy": coin, "instType": "CONTRACTS", "period": "1H"})
                if tr.status_code == 200:
                    for item in tr.json().get("data", []):
                        ts_h = (int(item[0]) // 3_600_000) * 3_600_000
                        sell_v = float(item[1])
                        buy_v = float(item[2])
                        tot = buy_v + sell_v
                        if tot > 0:
                            taker_ratio_by_hour[ts_h] = buy_v / tot
            except Exception:
                pass
            try:
                oir = cli.get(OKX_OI_VOL_URL, params={"ccy": coin, "period": "1H"})
                if oir.status_code == 200:
                    for item in oir.json().get("data", []):
                        ts_h = (int(item[0]) // 3_600_000) * 3_600_000
                        oi_by_hour[ts_h] = float(item[1])
            except Exception:
                pass

            fund_by_hour: dict[int, float] = {}
            cursor = start_ms
            for _ in range(4):
                f_resp = cli.post(
                    HYPERLIQUID_INFO_URL,
                    json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": now_ms},
                )
                if f_resp.status_code != 200:
                    break
                batch = f_resp.json()
                if not batch:
                    break
                for f in batch:
                    ts_h = (int(f["time"]) // 3_600_000) * 3_600_000
                    fund_by_hour[ts_h] = float(f["fundingRate"])
                last_t = int(batch[-1]["time"])
                if last_t <= cursor or len(batch) < 500:
                    break
                cursor = last_t + 1

            dvol_cur = coin if coin in ("BTC", "ETH") else "ETH"
            last_dvol = 50.0
            last_oi = 0.0
            for c in candles:
                open_ts = int(c["t"])
                close_ts = int(c["T"])
                ts_h = (open_ts // 3_600_000) * 3_600_000
                if (dvol_cur, ts_h) in dvol_map:
                    last_dvol = dvol_map[(dvol_cur, ts_h)]
                if ts_h in oi_by_hour:
                    last_oi = oi_by_hour[ts_h]
                buy_frac = float(taker_ratio_by_hour.get(ts_h, 0.5))
                ls_ratio = buy_frac / max(1.0 - buy_frac, 1e-4)
                vol_c = float(c["v"])
                rows.append(
                    {
                        "symbol": sym,
                        "open_ts_ms": open_ts,
                        "close_ts_ms": close_ts,
                        "open": float(c["o"]),
                        "high": float(c["h"]),
                        "low": float(c["l"]),
                        "close": float(c["c"]),
                        "volume": vol_c,
                        "taker_buy_volume": vol_c * buy_frac,
                        "sum_open_interest": float(last_oi),
                        "sum_taker_ls_vol_ratio": float(np.clip(ls_ratio, 0.1, 10.0)),
                        "funding_rate": float(fund_by_hour.get(ts_h, 0.0)),
                        "funding_interval_hours": 1,
                        "dvol_close": float(last_dvol),
                        "usdc_usdt_price": 1.0,
                    }
                )

    return pl.DataFrame(rows).sort(["symbol", "close_ts_ms"])


class LiveQRSACv3Brain:
    """Ensamble 5-seed QR-SAC v3 + Priors LightGBM Fold-3 + Escudo BTC + Moduladores Bloque 2."""

    def __init__(self, ckpt_dir: Path = Path("artifacts/qrsac_v3_run1")) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.actors: list[AsymmetricLeverageActor] = []
        self.medians: list[np.ndarray] = []
        self.iqrs: list[np.ndarray] = []
        self.lgbm_6b = None
        self.lgbm_18b = None

        ckpt_paths = sorted(self.ckpt_dir.glob("best_fold3_seed*.pt"))
        if not ckpt_paths:
            ckpt_paths = sorted(self.ckpt_dir.glob("best_fold*.pt"))[-5:]
        if not ckpt_paths:
            raise FileNotFoundError(f"No se encontraron checkpoints en {self.ckpt_dir}")

        for p in ckpt_paths:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            actor = AsymmetricLeverageActor(n_assets=3, n_features=14, d_model=32, hidden_dim=128)
            actor.load_state_dict(ckpt["actor_state_dict"])
            actor.eval()
            self.actors.append(actor)
            self.medians.append(np.asarray(ckpt["scaler_median"], dtype=np.float32))
            self.iqrs.append(np.maximum(np.asarray(ckpt["scaler_iqr"], dtype=np.float32), 1e-6))

        p6 = self.ckpt_dir / "lgbm_prior_6b.txt"
        p18 = self.ckpt_dir / "lgbm_prior_18b.txt"
        if p6.exists() and p18.exists():
            try:
                import lightgbm as lgb

                self.lgbm_6b = lgb.Booster(model_file=str(p6))
                self.lgbm_18b = lgb.Booster(model_file=str(p18))
            except Exception:
                self.lgbm_6b = None
                self.lgbm_18b = None

    def predict_weights(
        self,
        current_weights: list[float] | None = None,
        equity_usd: float = 50.0,
        current_dd: float = 0.0,
        hourly_pit_df: pl.DataFrame | None = None,
        hl_whales: dict[str, float] | None = None,
        block2_ctx: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Calcula pesos objetivos [1, 3] (BTC, ETH, SOL) fieles a SHIELD_B_B2_ALL."""
        df_1h = hourly_pit_df if hourly_pit_df is not None else fetch_live_hourly_pit_df()
        b2 = block2_ctx if block2_ctx is not None else (
            fetch_live_block2_context() if hourly_pit_df is None else {
                "fng_value": 50.0, "macro_risk_on_score": 0.0, "macro_blackout": False,
                "ibit_ret_5d": 0.0, "qqq_ret_5d": 0.0, "dxy_ret_5d": 0.0,
            }
        )
        panel = build_4h_quant_panel_v2(df_1h)

        latest_per_sym = (
            panel.sort(["symbol", "bar_4h_id"])
            .group_by("symbol")
            .tail(1)
            .sort("symbol")
        )
        sym_order = {"BTCUSDT": 0, "ETHUSDT": 1, "SOLUSDT": 2}
        rows_sorted = sorted(latest_per_sym.to_dicts(), key=lambda r: sym_order[r["symbol"]])
        if len(rows_sorted) != 3:
            return torch.zeros((1, 3), dtype=torch.float32), {"status": "incomplete_symbols", "count": len(rows_sorted)}

        meta_12 = np.array(
            [[float(r.get(col, 0.0) or 0.0) for col in META_BASE_FEATURE_NAMES] for r in rows_sorted],
            dtype=np.float32,
        )

        # Priors LightGBM exactos de Fold-3 (40 features + asset_id)
        priors_2 = np.zeros((3, 2), dtype=np.float32)
        lgbm_active = False
        if self.lgbm_6b is not None and self.lgbm_18b is not None:
            feat_40 = np.array(
                [[float(r.get(col, 0.0) or 0.0) for col in QUANT_4H_V2_FEATURE_COLS] for r in rows_sorted],
                dtype=np.float32,
            )
            a_ids = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
            x_lgbm = np.concatenate([feat_40, a_ids], axis=-1)
            priors_2[:, 0] = self.lgbm_6b.predict(x_lgbm).astype(np.float32)
            priors_2[:, 1] = self.lgbm_18b.predict(x_lgbm).astype(np.float32)
            lgbm_active = True

        raw_14 = np.concatenate([meta_12, priors_2], axis=-1)

        w_prev = torch.tensor(current_weights or [0.0, 0.0, 0.0], dtype=torch.float32).view(1, 3)
        gross_lev = w_prev.abs().sum(dim=-1, keepdim=True)
        net_exp = w_prev.sum(dim=-1, keepdim=True)
        dd_t = torch.tensor([[float(max(0.0, current_dd))]], dtype=torch.float32)
        log_eq = torch.tensor([[float(np.log(max(equity_usd / 50.0, 1e-4)))]], dtype=torch.float32)
        rvol_vals = torch.tensor([[float(r.get("rvol_60b", 0.5) or 0.5) for r in rows_sorted]], dtype=torch.float32)
        vol_reg = rvol_vals.mean(dim=-1, keepdim=True)
        port_state = torch.cat([w_prev, gross_lev, net_exp, dd_t, log_eq, vol_reg], dim=-1)

        preds: list[torch.Tensor] = []
        with torch.no_grad():
            for actor, med, iqr in zip(self.actors, self.medians, self.iqrs):
                norm_x = np.clip((raw_14 - med) / iqr, -10.0, 10.0)
                win = torch.tensor(norm_x, dtype=torch.float32).view(1, 1, 3, 14)
                w_seed, _ = actor.act_deterministic(win, port_state)
                preds.append(w_seed)

        w_ens = torch.stack(preds, dim=0).mean(dim=0)
        fng_val = float(b2.get("fng_value", 50.0))

        # Orquestador 2-Regímenes S01 (RANGE eliminado por auditoría OOS 2024-2026):
        # - BULL: QR-SAC v3 (5 seeds) con Escudo de Régimen BTC (SHIELD_B)
        # - BEAR: Especialista bajista estructural (solo cuando BTC < SMA120-2% y < SMA300-1%, con anti-squeeze/capitulación)
        btc_sma120 = float(rows_sorted[0].get("btc_dist_sma120", 0.0) or 0.0)
        btc_sma300 = float(rows_sorted[0].get("btc_dist_sma300", 0.0) or 0.0)
        btc_adx = float(rows_sorted[0].get("adx_norm_14b", 0.22) or 0.22)
        bear_regime = (btc_sma120 < 0.0) and (btc_sma300 < 0.0)

        w_bull_arr = w_ens[0].numpy().astype(np.float32)
        w_sb_arr = np.where((bear_regime) & (w_bull_arr > 0.0), 0.0, w_bull_arr)

        w_bear_arr = compute_bear_specialist_weights_np(
            dist_sma120=np.array([float(r.get("dist_sma120", 0.0) or 0.0) for r in rows_sorted], dtype=np.float32),
            dist_sma300=np.array([float(r.get("dist_sma300", 0.0) or 0.0) for r in rows_sorted], dtype=np.float32),
            ret_18b=np.array([float(r.get("ret_18b", 0.0) or 0.0) for r in rows_sorted], dtype=np.float32),
            ret_42b=np.array([float(r.get("ret_42b", 0.0) or 0.0) for r in rows_sorted], dtype=np.float32),
            vwap_dist_6b=np.array([float(r.get("vwap_dist_6b", 0.0) or 0.0) for r in rows_sorted], dtype=np.float32),
            rsi_norm_30b=np.array([float(r.get("rsi_norm_30b", 0.5) or 0.5) for r in rows_sorted], dtype=np.float32),
            z_funding_180b=np.array([float(r.get("z_funding_180b", 0.0) or 0.0) for r in rows_sorted], dtype=np.float32),
            obv_roc_20b=np.array([float(r.get("obv_roc_20b", 0.0) or 0.0) for r in rows_sorted], dtype=np.float32),
            btc_dist_sma120=btc_sma120,
            btc_dist_sma300=btc_sma300,
            fng_value=fng_val,
            max_short_weight=0.75,
        )
        bear_short_activated = bool(np.any(w_bear_arr < 0.0))

        # Combinación probabilística suave 2-regímenes (B_SOFT_PROB_2MOD: +39.65%, Sharpe 0.969, DD 12.29% OOS)
        reg = compute_regime_probabilities_np(btc_sma120, btc_sma300, btc_adx, enable_range=False)
        w_combo_arr = (reg.p_bull * w_sb_arr) + (reg.p_bear * w_bear_arr)
        w_combo = torch.tensor(np.array([w_combo_arr], dtype=np.float32), dtype=torch.float32)
        cfg_vt = Block1RiskConfig(
            target_ann_vol=0.55,
            vol_scale_min=0.45,
            vol_scale_max=1.35,
            dd_brake_start=0.05,
            dd_brake_full=0.14,
            dd_brake_min_scale=0.30,
        )
        w_shielded = apply_vol_target_and_dd_brake(w_combo, rvol_vals, dd_t.squeeze(-1), cfg_vt)

        # Moduladores Bloque 2 (Fear & Greed + Macro ETFs + Ballenas Hyperliquid)
        if fng_val >= 78.0:
            w_shielded = torch.where(w_shielded > 0.0, w_shielded * 0.85, w_shielded)
        elif fng_val <= 22.0:
            w_shielded = torch.where(w_shielded < 0.0, w_shielded * 0.75, w_shielded)

        macro_score = float(b2.get("macro_risk_on_score", 0.0))
        if macro_score <= -0.04:
            w_shielded = torch.where(w_shielded > 0.0, w_shielded * 0.80, w_shielded)
        elif macro_score >= 0.04:
            w_shielded = torch.where(w_shielded < 0.0, w_shielded * 0.80, w_shielded)

        if hl_whales:
            w_list = w_shielded[0].tolist()
            for idx, coin in enumerate(("BTC", "ETH", "SOL")):
                wh = float(hl_whales.get(coin, 0.0) or 0.0)
                if abs(wh) >= 0.35 and w_list[idx] != 0.0:
                    w_list[idx] *= 1.10 if (w_list[idx] * wh > 0.0) else 0.85
            w_shielded = clip_asymmetric_weights(
                torch.tensor([w_list], dtype=torch.float32),
                max_long=cfg_vt.max_long,
                max_short=cfg_vt.max_short,
                max_leverage=cfg_vt.max_leverage,
            )

        meta = {
            "n_seeds": len(self.actors),
            "lgbm_priors_active": lgbm_active,
            "lgbm_priors_6b": [round(float(x), 5) for x in priors_2[:, 0].tolist()],
            "lgbm_priors_18b": [round(float(x), 5) for x in priors_2[:, 1].tolist()],
            "bar_4h_id": int(rows_sorted[0]["bar_4h_id"]),
            "btc_dist_sma120": round(btc_sma120, 4),
            "btc_dist_sma300": round(btc_sma300, 4),
            "regime_label": reg.label,
            "p_bull": reg.p_bull,
            "p_range": reg.p_range,
            "p_bear": reg.p_bear,
            "w_bull_specialist": [round(float(x), 4) for x in w_sb_arr.tolist()],
            "w_bear_specialist": [round(float(x), 4) for x in w_bear_arr.tolist()],
            "bear_regime_shield": bear_regime,
            "bear_short_activated": bear_short_activated,
            "rvol_60b_mean": round(float(vol_reg.item()), 4),
            "fng_value": fng_val,
            "macro_risk_on_score": macro_score,
            "macro_blackout": bool(b2.get("macro_blackout", False)),
            "raw_weights": [round(float(x), 4) for x in w_ens[0].tolist()],
            "shielded_weights": [round(float(x), 4) for x in w_shielded[0].tolist()],
        }
        return w_shielded, meta
