"""Estrategia S02: Altcoins / Memecoins Breakout Inicial + Blow-Off Short tras agotamiento."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import httpx
import numpy as np

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
CORE_MAJORS = {"BTC", "ETH", "SOL"}


@dataclass(frozen=True)
class MemeCandidate:
    coin: str
    mark_px: float
    prev_day_px: float
    ret_24h_pct: float
    day_ntl_vlm: float
    oi_usd: float
    funding_1h: float
    max_leverage: int


@dataclass(frozen=True)
class MemeSignal15m:
    coin: str
    phase: Literal["BREAKOUT_LONG", "BLOWOFF_SHORT", "NONE"]
    direction: int  # +1, -1, 0
    conviction: float
    atr_15m: float
    vol_imb_15m: float
    ret_from_6h_high_pct: float
    ret_from_48h_low_pct: float
    reason: str


def scan_hyperliquid_alt_universe(
    meta_and_ctxs: list[Any] | None = None,
    min_day_vlm_usd: float = 3_000_000.0,
    min_oi_usd: float = 1_000_000.0,
    min_abs_ret_24h_pct: float = 4.0,
    top_k: int = 15,
    timeout: float = 10.0,
) -> list[MemeCandidate]:
    """Filtra los ~235 perps de Hyperliquid excluyendo BTC/ETH/SOL y ordena por volatilidad 24h."""
    if meta_and_ctxs is None:
        with httpx.Client(timeout=timeout) as cli:
            r = cli.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"})
            r.raise_for_status()
            meta_and_ctxs = r.json()

    universe = meta_and_ctxs[0]["universe"]
    ctxs = meta_and_ctxs[1]
    out: list[MemeCandidate] = []
    for meta, ctx in zip(universe, ctxs):
        coin = str(meta.get("name", ""))
        if not coin or coin in CORE_MAJORS:
            continue
        mark_px = float(ctx.get("markPx", 0.0) or 0.0)
        prev_px = float(ctx.get("prevDayPx", 0.0) or 0.0)
        vlm = float(ctx.get("dayNtlVlm", 0.0) or 0.0)
        oi_usd = float(ctx.get("openInterest", 0.0) or 0.0) * mark_px
        funding_1h = float(ctx.get("funding", 0.0) or 0.0)
        if mark_px <= 0.0 or prev_px <= 0.0:
            continue
        if vlm < min_day_vlm_usd or oi_usd < min_oi_usd:
            continue
        ret_24h_pct = ((mark_px / prev_px) - 1.0) * 100.0
        if abs(ret_24h_pct) < min_abs_ret_24h_pct:
            continue
        out.append(
            MemeCandidate(
                coin=coin,
                mark_px=mark_px,
                prev_day_px=prev_px,
                ret_24h_pct=round(ret_24h_pct, 2),
                day_ntl_vlm=vlm,
                oi_usd=oi_usd,
                funding_1h=funding_1h,
                max_leverage=int(meta.get("maxLeverage", 3) or 3),
            )
        )

    out.sort(key=lambda c: abs(c.ret_24h_pct), reverse=True)
    return out[:top_k]


def evaluate_meme_pattern_15m(
    coin: str,
    candles_15m: list[dict[str, Any]],
    funding_1h: float,
    l2_obi: float = 0.0,
    allow_long_breakout: bool = True,
    allow_short_blowoff: bool = True,
) -> MemeSignal15m:
    """Evalúa Breakout Inicial (Fase A) o Agotamiento Post-Pump (Fase B) sobre velas 15m causales.

    Requiere al menos 48 velas 15m (~12h); idealmente 192 velas (~48h).
    """
    if len(candles_15m) < 48:
        return MemeSignal15m(coin, "NONE", 0, 0.0, 0.0, 0.0, 0.0, 0.0, "Historial < 48 velas 15m")

    closes = np.array([float(c["c"]) for c in candles_15m], dtype=np.float64)
    highs = np.array([float(c["h"]) for c in candles_15m], dtype=np.float64)
    lows = np.array([float(c["l"]) for c in candles_15m], dtype=np.float64)
    opens = np.array([float(c["o"]) for c in candles_15m], dtype=np.float64)
    vols = np.array([float(c["v"]) for c in candles_15m], dtype=np.float64)

    # Usar última vela cerrada (penúltima si viene serie en vivo) o última en backtest
    c_now = closes[-1]
    h_now = highs[-1]
    l_now = lows[-1]
    o_now = opens[-1]
    v_now = vols[-1]

    # ATR_15m(14) causal
    trs = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    atr_15m = float(np.mean(trs[-14:])) if len(trs) >= 14 else float(np.mean(trs))
    vol_imb_15m = float(np.clip((c_now - o_now) / max(h_now - l_now, 1e-9), -1.0, 1.0))

    # Ventanas causales
    win_48h = min(len(closes), 192)
    win_24h = min(len(closes) - 1, 96)
    win_6h = min(len(closes), 24)
    win_4h = min(len(closes), 16)

    low_48h = float(np.min(lows[-win_48h:]))
    high_24h_prev = float(np.max(highs[-win_24h - 1 : -1])) if len(highs) > 2 else float(np.max(highs))
    high_6h = float(np.max(highs[-win_6h:]))

    ret_from_48h_low_pct = ((c_now / max(low_48h, 1e-9)) - 1.0) * 100.0
    ret_from_6h_high_pct = ((c_now / max(high_6h, 1e-9)) - 1.0) * 100.0
    ret_24h_pct = ((c_now / max(closes[-win_24h], 1e-9)) - 1.0) * 100.0

    sma_vol_20 = float(np.mean(vols[-21:-1])) if len(vols) > 21 else float(np.mean(vols))
    vol_ratio = v_now / max(sma_vol_20, 1e-9)

    ema20 = float(np.mean(closes[-20:]))
    vwap_4h = float(np.sum(closes[-win_4h:] * vols[-win_4h:]) / max(np.sum(vols[-win_4h:]), 1e-9))

    # FASE B: BLOW-OFF SHORT (prioridad tras pump parabólico + rechazo confirmado)
    if allow_short_blowoff:
        had_pump = (ret_from_48h_low_pct >= 20.0) or (ret_24h_pct >= 16.0)
        rejected = -10.5 <= ret_from_6h_high_pct <= -2.5
        broken_support = (c_now < vwap_4h) and (c_now < ema20)
        bear_candle = c_now < o_now
        if had_pump and rejected and broken_support and bear_candle:
            if funding_1h < -0.0001:
                return MemeSignal15m(
                    coin,
                    "NONE",
                    0,
                    0.0,
                    atr_15m,
                    vol_imb_15m,
                    round(ret_from_6h_high_pct, 2),
                    round(ret_from_48h_low_pct, 2),
                    f"Bloqueado anti-squeeze (funding_1h={funding_1h*100:.4f}%)",
                )
            if l2_obi > 0.45:
                return MemeSignal15m(
                    coin,
                    "NONE",
                    0,
                    0.0,
                    atr_15m,
                    vol_imb_15m,
                    round(ret_from_6h_high_pct, 2),
                    round(ret_from_48h_low_pct, 2),
                    f"Bloqueado por libro L2 comprador (obi={l2_obi:+.2f})",
                )
            conv = float(np.clip(0.55 + 0.01 * min(ret_from_48h_low_pct, 40.0), 0.50, 0.95))
            return MemeSignal15m(
                coin,
                "BLOWOFF_SHORT",
                -1,
                round(conv, 3),
                atr_15m,
                vol_imb_15m,
                round(ret_from_6h_high_pct, 2),
                round(ret_from_48h_low_pct, 2),
                f"Agotamiento post-pump (+{ret_from_48h_low_pct:.1f}% desde min 48h, rechazo {ret_from_6h_high_pct:.1f}%, bajo VWAP4h/EMA20)",
            )

    # FASE A: BREAKOUT LONG (impulso inicial limpio con volumen y sin euforia extrema)
    if allow_long_breakout:
        clean_impulse = 6.0 <= ret_24h_pct <= 28.0
        breakout = c_now > high_24h_prev
        vol_spike = vol_ratio >= 2.0
        bull_candle = c_now > o_now
        if clean_impulse and breakout and vol_spike and bull_candle:
            if funding_1h > 0.0005:
                return MemeSignal15m(
                    coin,
                    "NONE",
                    0,
                    0.0,
                    atr_15m,
                    vol_imb_15m,
                    round(ret_from_6h_high_pct, 2),
                    round(ret_from_48h_low_pct, 2),
                    f"Breakout descartado por funding eufórico ({funding_1h*100:.4f}%)",
                )
            if l2_obi < -0.25:
                return MemeSignal15m(
                    coin,
                    "NONE",
                    0,
                    0.0,
                    atr_15m,
                    vol_imb_15m,
                    round(ret_from_6h_high_pct, 2),
                    round(ret_from_48h_low_pct, 2),
                    f"Breakout descartado por muro vendedor L2 (obi={l2_obi:+.2f})",
                )
            conv = float(np.clip(0.50 + 0.08 * min(vol_ratio, 5.0), 0.50, 0.92))
            return MemeSignal15m(
                coin,
                "BREAKOUT_LONG",
                1,
                round(conv, 3),
                atr_15m,
                vol_imb_15m,
                round(ret_from_6h_high_pct, 2),
                round(ret_from_48h_low_pct, 2),
                f"Breakout 24h (+{ret_24h_pct:.1f}%, vol {vol_ratio:.1f}x SMA20)",
            )

    return MemeSignal15m(
        coin,
        "NONE",
        0,
        0.0,
        atr_15m,
        vol_imb_15m,
        round(ret_from_6h_high_pct, 2),
        round(ret_from_48h_low_pct, 2),
        "En observación (sin patrón completo)",
    )
