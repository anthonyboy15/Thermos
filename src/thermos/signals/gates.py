"""Compuertas duras k=0 (sin parámetros entrenables): apagón macro, basis HL-Binance y peg USDC."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateSnapshot:
    is_macro_blackout: bool = False
    hl_binance_basis_bps: float = 0.0
    usdc_usdt_price: float = 1.0
    range_atr_ratio: float = 1.0


def check_structural_gates(
    snap: GateSnapshot,
    max_hl_binance_basis_bps: float = 35.0,
    usdc_peg_min: float = 0.995,
    usdc_peg_max: float = 1.005,
    max_active_waterfall_atr_mult: float = 2.80,
) -> tuple[bool, str]:
    """Evalúa compuertas estructurales de microestructura sin parámetros optimizables."""
    if snap.is_macro_blackout:
        return False, "MACRO_BLACKOUT"
    if abs(snap.hl_binance_basis_bps) > max_hl_binance_basis_bps:
        return False, "BASIS_DIVERGENCE_HIGH"
    if not (usdc_peg_min <= snap.usdc_usdt_price <= usdc_peg_max):
        return False, "USDC_DEPEG_GUARD"
    if snap.range_atr_ratio > max_active_waterfall_atr_mult:
        return False, "ACTIVE_WATERFALL_CRASH"
    return True, "OK"
