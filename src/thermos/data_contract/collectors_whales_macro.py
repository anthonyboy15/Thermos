"""Colectores y transformaciones PIT ($0/mes) para Macro/ETFs (#6) y Ballenas Hyperliquid L1 (#7)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx
import polars as pl

HLP_VAULT_ADDRESS = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"
HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
HYPERLIQUID_VAULTS_URL = "https://stats-data.hyperliquid.xyz/Mainnet/vaults"


def compute_causal_macro_etf_features_4h(
    bars_ts_ms: pl.Series | list[int],
    macro_daily_df: pl.DataFrame,
) -> pl.DataFrame:
    """Alinea proxies Macro/ETFs (IBIT, QQQ, DXY, GLD) a barras 4h usando `available_ts_ms <= close_ts_ms`."""
    base = pl.DataFrame({"close_ts_ms": bars_ts_ms}).sort("close_ts_ms")
    if macro_daily_df.is_empty():
        return base.with_columns(
            [
                pl.lit(0.0).alias("etf_ibit_ret_5d"),
                pl.lit(0.0).alias("qqq_ret_5d"),
                pl.lit(0.0).alias("dxy_ret_5d"),
                pl.lit(0.0).alias("macro_risk_on_score"),
            ]
        )

    out = base
    for ticker, col_name in [("IBIT", "etf_ibit_ret_5d"), ("QQQ", "qqq_ret_5d"), ("DX-Y.NYB", "dxy_ret_5d")]:
        sub = (
            macro_daily_df.filter(pl.col("ticker") == ticker)
            .sort("available_ts_ms")
            .with_columns(
                (pl.col("close") / pl.col("close").shift(5) - 1.0).fill_null(0.0).alias(col_name)
            )
            .select(["available_ts_ms", col_name])
        )
        if sub.is_empty():
            out = out.with_columns(pl.lit(0.0).alias(col_name))
        else:
            out = out.join_asof(
                sub,
                left_on="close_ts_ms",
                right_on="available_ts_ms",
                strategy="backward",
            ).drop("available_ts_ms")
            out = out.with_columns(pl.col(col_name).fill_null(0.0))

    # Score causal risk-on: QQQ + IBIT positivos y DXY débil
    out = out.with_columns(
        (0.5 * out["etf_ibit_ret_5d"] + 0.5 * out["qqq_ret_5d"] - 0.5 * out["dxy_ret_5d"])
        .clip(-0.25, 0.25)
        .alias("macro_risk_on_score")
    )
    return out


def compute_macro_event_blackout_mask(
    bars_ts_ms: list[int],
    ff_events: list[dict[str, Any]],
    window_ms: int = 7_200_000,
) -> list[bool]:
    """Devuelve True en barras dentro de ±2h de eventos High-Impact USD (FOMC/CPI/NFP)."""
    high_usd_ms: list[int] = []
    for ev in ff_events:
        if str(ev.get("country", "")).upper() != "USD":
            continue
        if str(ev.get("impact", "")).lower() != "high":
            continue
        date_str = str(ev.get("date", "")).strip()
        if not date_str:
            continue
        try:
            dt = datetime.fromisoformat(date_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            high_usd_ms.append(int(dt.astimezone(timezone.utc).timestamp() * 1000))
        except ValueError:
            continue

    if not high_usd_ms:
        return [False] * len(bars_ts_ms)
    return [any(abs(ts - ev_ts) <= window_ms for ev_ts in high_usd_ms) for ts in bars_ts_ms]


def parse_hyperliquid_clearinghouse_positions(payload: dict[str, Any]) -> dict[str, float]:
    """Extrae exposición neta USD (Long > 0, Short < 0) por moneda desde clearinghouseState."""
    net_usd: dict[str, float] = {}
    for entry in payload.get("assetPositions", []):
        pos = entry.get("position", {})
        coin = str(pos.get("coin", "")).upper()
        if not coin:
            continue
        szi = float(pos.get("szi", 0.0) or 0.0)
        pos_val = abs(float(pos.get("positionValue", 0.0) or 0.0))
        signed_val = pos_val if szi >= 0 else -pos_val
        net_usd[coin] = net_usd.get(coin, 0.0) + signed_val
    return net_usd


def select_smart_hyperliquid_vaults(
    vaults_payload: list[dict[str, Any]],
    min_tvl_usd: float = 100_000.0,
    min_apr: float = 0.15,
    top_k: int = 10,
) -> list[str]:
    """Filtra vaults Hyperliquid por TVL y APR sostenido (evita apuestas de bajo TVL)."""
    ranked: list[tuple[float, str]] = []
    for item in vaults_payload:
        summary = item.get("summary", item)
        addr = str(summary.get("vaultAddress", "")).strip()
        if not addr or bool(summary.get("isClosed", False)):
            continue
        tvl = float(summary.get("tvl", 0.0) or 0.0)
        apr = float(item.get("apr", summary.get("apr", 0.0)) or 0.0)
        if tvl >= min_tvl_usd and apr >= min_apr:
            ranked.append((apr * min(tvl / min_tvl_usd, 5.0), addr))
    ranked.sort(reverse=True)
    return [addr for _, addr in ranked[:top_k]]


class HyperliquidWhaleSensor:
    """Sensor en vivo ($0/mes, forward-only) de posicionamiento HLP + Smart Vaults en L1."""

    def __init__(self, timeout: float = 15.0) -> None:
        self.client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self.client.close()

    def fetch_clearinghouse_net_usd(self, address: str = HLP_VAULT_ADDRESS) -> dict[str, float]:
        r = self.client.post(HYPERLIQUID_INFO_URL, json={"type": "clearinghouseState", "user": address})
        r.raise_for_status()
        return parse_hyperliquid_clearinghouse_positions(r.json())

    def fetch_smart_vault_consensus(self, top_k: int = 8) -> dict[str, float]:
        """Calcula consenso neto normalizado [-1, +1] por moneda entre HLP y top Smart Vaults."""
        r = self.client.get(HYPERLIQUID_VAULTS_URL)
        r.raise_for_status()
        addrs = [HLP_VAULT_ADDRESS] + select_smart_hyperliquid_vaults(r.json(), top_k=top_k)
        agg: dict[str, list[float]] = {}
        for addr in dict.fromkeys(addrs):
            pos = self.fetch_clearinghouse_net_usd(addr)
            tot = sum(abs(v) for v in pos.values())
            if tot <= 1e-6:
                continue
            for coin, val in pos.items():
                agg.setdefault(coin, []).append(val / tot)
        return {coin: float(sum(vals) / len(vals)) for coin, vals in agg.items() if vals}
