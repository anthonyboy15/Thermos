"""Inferencia en vivo del cerebro QR-SAC v3 (SHIELD_B) sobre velas 4h causales de Hyperliquid + Deribit."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import torch

from thermos.features.quant_factors_4h import build_4h_quant_panel_v2
from thermos.rl.qrsac_v3 import META_BASE_FEATURE_NAMES, AsymmetricLeverageActor
from thermos.signals.portfolio_fusion import Block1RiskConfig, apply_vol_target_and_dd_brake

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
COIN_TO_SYMBOL = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"}


def fetch_live_hourly_pit_df(hours_back: int = 1360, timeout: float = 15.0) -> pl.DataFrame:
    """Descarga ~56 días de velas 1h y funding 1h desde Hyperliquid /info + DVOL Deribit (100% US-friendly)."""
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - int(hours_back) * 3_600_000
    rows: list[dict[str, Any]] = []

    with httpx.Client(timeout=timeout) as cli:
        # 1. DVOL 1h de Deribit para BTC y ETH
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

        # 2. Velas 1h + Funding 1h desde Hyperliquid /info
        for coin, sym in COIN_TO_SYMBOL.items():
            c_resp = cli.post(
                HYPERLIQUID_INFO_URL,
                json={"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": now_ms}},
            )
            c_resp.raise_for_status()
            candles = c_resp.json()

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
            for c in candles:
                open_ts = int(c["t"])
                close_ts = int(c["T"])
                ts_h = (open_ts // 3_600_000) * 3_600_000
                if (dvol_cur, ts_h) in dvol_map:
                    last_dvol = dvol_map[(dvol_cur, ts_h)]
                rows.append(
                    {
                        "symbol": sym,
                        "open_ts_ms": open_ts,
                        "close_ts_ms": close_ts,
                        "open": float(c["o"]),
                        "high": float(c["h"]),
                        "low": float(c["l"]),
                        "close": float(c["c"]),
                        "volume": float(c["v"]),
                        "taker_buy_volume": float(c["v"]) * 0.5,
                        "sum_open_interest": 0.0,
                        "sum_taker_ls_vol_ratio": 1.0,
                        "funding_rate": float(fund_by_hour.get(ts_h, 0.0)),
                        "funding_interval_hours": 1,
                        "dvol_close": float(last_dvol),
                        "usdc_usdt_price": 1.0,
                    }
                )

    return pl.DataFrame(rows).sort(["symbol", "close_ts_ms"])


class LiveQRSACv3Brain:
    """Ensamble de 5 semillas QR-SAC v3 (Fold 3) + Escudo de Régimen BTC + Vol-Target."""

    def __init__(self, ckpt_dir: Path = Path("artifacts/qrsac_v3_run1")) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.actors: list[AsymmetricLeverageActor] = []
        self.medians: list[np.ndarray] = []
        self.iqrs: list[np.ndarray] = []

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

    def predict_weights(
        self,
        current_weights: list[float] | None = None,
        equity_usd: float = 50.0,
        current_dd: float = 0.0,
        hourly_pit_df: pl.DataFrame | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Calcula pesos objetivos [1, 3] (BTC, ETH, SOL) con escudo de régimen BTC."""
        df_1h = hourly_pit_df if hourly_pit_df is not None else fetch_live_hourly_pit_df()
        panel = build_4h_quant_panel_v2(df_1h)

        # Extraer la barra 4h cerrada más reciente común a los 3 activos
        latest_per_sym = (
            panel.sort(["symbol", "bar_4h_id"])
            .group_by("symbol")
            .tail(1)
            .sort("symbol")
        )
        # Orden canónico: BTCUSDT, ETHUSDT, SOLUSDT
        sym_order = {"BTCUSDT": 0, "ETHUSDT": 1, "SOLUSDT": 2}
        rows_sorted = sorted(latest_per_sym.to_dicts(), key=lambda r: sym_order[r["symbol"]])
        if len(rows_sorted) != 3:
            return torch.zeros((1, 3), dtype=torch.float32), {"status": "incomplete_symbols", "count": len(rows_sorted)}

        meta_12 = np.array(
            [[float(r.get(col, 0.0) or 0.0) for col in META_BASE_FEATURE_NAMES] for r in rows_sorted],
            dtype=np.float32,
        )
        # Completar las 2 columnas de prior con 0.0 (mediana neutral del entrenamiento)
        raw_14 = np.concatenate([meta_12, np.zeros((3, 2), dtype=np.float32)], axis=-1)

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
        w_vol = apply_vol_target_and_dd_brake(w_ens, rvol_vals, dd_t.squeeze(-1), Block1RiskConfig())

        # Escudo de Régimen BTC (SHIELD_B): si BTC < SMA120 y BTC < SMA300, bloquea nuevos Longs
        btc_sma120 = float(rows_sorted[0].get("btc_dist_sma120", 0.0) or 0.0)
        btc_sma300 = float(rows_sorted[0].get("btc_dist_sma300", 0.0) or 0.0)
        bear_regime = (btc_sma120 < 0.0) and (btc_sma300 < 0.0)
        w_shielded = torch.where(w_vol > 0.0, torch.zeros_like(w_vol), w_vol) if bear_regime else w_vol

        meta = {
            "n_seeds": len(self.actors),
            "bar_4h_id": int(rows_sorted[0]["bar_4h_id"]),
            "btc_dist_sma120": round(btc_sma120, 4),
            "btc_dist_sma300": round(btc_sma300, 4),
            "bear_regime_shield": bear_regime,
            "rvol_60b_mean": round(float(vol_reg.item()), 4),
            "raw_weights": [round(float(x), 4) for x in w_ens[0].tolist()],
            "shielded_weights": [round(float(x), 4) for x in w_shielded[0].tolist()],
        }
        return w_shielded, meta
