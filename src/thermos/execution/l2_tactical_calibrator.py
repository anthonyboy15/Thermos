"""Calibrador táctico L2 + Volume Imbalance para entradas Maker ALO (calibrado con aggTrades)."""

from __future__ import annotations

from typing import Any


def compute_l2_orderbook_imbalance(levels: list[list[dict[str, Any]]], depth: int = 5) -> float:
    """Calcula Order Book Imbalance OBI in [-1, +1] desde los primeros `depth` niveles de Hyperliquid `l2Book`."""
    if not levels or len(levels) < 2:
        return 0.0
    bids = levels[0][:depth]
    asks = levels[1][:depth]
    bid_usd = sum(float(x.get("px", 0.0)) * float(x.get("sz", 0.0)) for x in bids)
    ask_usd = sum(float(x.get("px", 0.0)) * float(x.get("sz", 0.0)) for x in asks)
    denom = bid_usd + ask_usd
    if denom <= 1e-9:
        return 0.0
    return max(-1.0, min(1.0, (bid_usd - ask_usd) / denom))


def select_calibrated_maker_offset_bps(
    is_buy: bool,
    volume_imbalance: float = 0.0,
    l2_obi: float = 0.0,
) -> float:
    """Selecciona offset Maker ALO (bps) según flujo tick-a-tick y libro L2 (calibración aggTrades).

    - Si el flujo corre a favor de nuestra dirección (aligned > +0.10): 5 bps (96.3% llenado, evita -205 bps miss).
    - Si el flujo es neutral (-0.10..+0.10): 10 bps (93.5% llenado, -2.2 bps markout).
    - Si el flujo retrocede hacia nuestra orden (aligned < -0.10): 18 bps (descuento pullback con >90% llenado).
    """
    side = 1.0 if is_buy else -1.0
    blended = 0.6 * float(volume_imbalance) + 0.4 * float(l2_obi)
    aligned = side * blended
    if aligned > 0.10:
        return 5.0
    if aligned < -0.10:
        return 18.0
    return 10.0
