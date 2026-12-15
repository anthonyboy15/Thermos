"""Dimensionamiento de posición exacto para $50 USDC respetando min_notional y szDecimals."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RiskSizingConfig:
    risk_per_trade_pct: float = 0.015
    stop_loss_min_pct: float = 0.020
    stop_loss_max_pct: float = 0.045
    exchange_min_notional_usd: float = 10.00
    # Ajuste 1: umbral de seguridad > $10.00; si P_quant < $10.50 -> SKIP_TRADE
    safe_min_notional_usd: float = 10.50
    max_gross_leverage_normal: float = 1.00
    max_gross_leverage_hard_cap: float = 1.50
    min_equity_floor_usd: float = 37.50


@dataclass(frozen=True)
class SizingResult:
    approved: bool
    reason: str
    size_contracts: float
    notional_usd: float
    risk_usd: float
    effective_leverage: float
    stop_loss_pct: float


def compute_position_size(
    equity_usd: float,
    mark_price: float,
    stop_loss_pct: float,
    sz_decimals: int,
    dvol_high_regime: bool = False,
    cfg: RiskSizingConfig | None = None,
) -> SizingResult:
    """Calcula contratos cuantizados hacia abajo respetando Ajuste 1 (DVOL y $10.50 floor).

    Nota (Ajuste 1): `dvol_high_regime` NO reduce `risk_per_trade_pct` (el ajuste de régimen
    ocurre en el endurecimiento de señal en `engine_s1.py`). Si tras cuantizar hacia abajo el
    nocional resulta < `safe_min_notional_usd` ($10.50), se omite el trade limpiamente.
    """
    c = cfg or RiskSizingConfig()
    _ = dvol_high_regime  # Se mantiene en firma para auditar que NO reduce r

    if equity_usd < c.min_equity_floor_usd:
        return SizingResult(False, "ACCOUNT_KILL_SWITCH_FLOOR", 0.0, 0.0, 0.0, 0.0, stop_loss_pct)
    if mark_price <= 0.0:
        return SizingResult(False, "INVALID_MARK_PRICE", 0.0, 0.0, 0.0, 0.0, stop_loss_pct)
    if not (c.stop_loss_min_pct <= stop_loss_pct <= c.stop_loss_max_pct):
        return SizingResult(False, "STOP_LOSS_OUT_OF_BOUNDS", 0.0, 0.0, 0.0, 0.0, stop_loss_pct)

    raw_risk_usd = equity_usd * c.risk_per_trade_pct
    raw_notional = raw_risk_usd / stop_loss_pct
    max_allowed_notional = equity_usd * c.max_gross_leverage_normal
    capped_notional = min(raw_notional, max_allowed_notional)

    step = 10.0 ** (-sz_decimals)
    raw_contracts = capped_notional / mark_price
    quantized_contracts = math.floor(raw_contracts / step) * step
    quantized_contracts = round(quantized_contracts, sz_decimals)
    quantized_notional = quantized_contracts * mark_price

    if quantized_contracts <= 0.0 or quantized_notional < c.safe_min_notional_usd:
        return SizingResult(
            approved=False,
            reason="BELOW_SAFE_MIN_NOTIONAL",
            size_contracts=0.0,
            notional_usd=quantized_notional,
            risk_usd=0.0,
            effective_leverage=0.0,
            stop_loss_pct=stop_loss_pct,
        )

    eff_lev = quantized_notional / equity_usd
    if eff_lev > c.max_gross_leverage_hard_cap:
        return SizingResult(False, "EXCEEDS_HARD_LEVERAGE_CAP", 0.0, 0.0, 0.0, eff_lev, stop_loss_pct)

    actual_risk_usd = quantized_notional * stop_loss_pct
    return SizingResult(
        approved=True,
        reason="APPROVED",
        size_contracts=quantized_contracts,
        notional_usd=quantized_notional,
        risk_usd=actual_risk_usd,
        effective_leverage=eff_lev,
        stop_loss_pct=stop_loss_pct,
    )
