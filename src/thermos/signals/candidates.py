"""Estrategias candidatas Fase 1: THERMOS-M1 (Momentum+Emoción) y THERMOS-S1v2 (Pánico DVOL+OI)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from thermos.signals.engine_s1 import SignalDecision
from thermos.signals.gates import GateSnapshot, check_structural_gates


@dataclass(frozen=True)
class M1TrendParams:
    """Candidato A: Momentum Semanal + Convicción de Funding + Veto de Euforia Taker (4 params)."""

    mom_168h_thresh: float = 0.045  # +4.5% semanal para Long (-4.5% para Short)
    funding_confirm_z: float = 0.0  # z_funding >= 0 para Long (<= 0 para Short)
    taker_euphoria_veto_z: float = 1.80  # Evita comprar picos de euforia Taker (Top 5%)
    holding_max_hours: int = 120  # 5 días con Trailing Stop causal


@dataclass(frozen=True)
class S1v2PanicParams:
    """Candidato B: Reversión por Pánico DVOL + Purga de OI + Agotamiento Taker (4 params)."""

    oi_drop_z_thresh: float = -1.80
    taker_panic_z_thresh: float = -1.20
    dvol_min_level: float = 55.0
    holding_max_hours: int = 48


def _horizon_expected_edge_bps(atr_pct_1h: float, holding_hours: int, capture_ratio: float = 0.25) -> float:
    """Escala el ATR causal de 1h al horizonte de retención (sqrt(H) * ATR_1h)."""
    return capture_ratio * math.sqrt(max(1, holding_hours)) * (atr_pct_1h * 10_000.0)


def _clamp_sl(atr_pct_1h: float, mult: float = 2.5, sl_min: float = 0.025, sl_max: float = 0.045) -> float:
    return max(sl_min, min(sl_max, mult * atr_pct_1h))


def evaluate_m1_long(
    mom_168h: float,
    z_funding: float,
    z_taker_ratio: float,
    atr_pct_1h: float,
    dvol_high_regime: bool,
    gates: GateSnapshot,
    params: M1TrendParams | None = None,
    round_trip_cost_bps: float = 20.0,
    min_edge_mult_normal: float = 2.50,
    min_edge_mult_high_dvol: float = 3.25,
) -> SignalDecision:
    p = params or M1TrendParams()
    sl_pct = _clamp_sl(atr_pct_1h, mult=3.0, sl_min=0.025, sl_max=0.045)
    tp_pct = 4.0 * sl_pct

    ok, gate_reason = check_structural_gates(gates)
    if not ok:
        return SignalDecision(0, gate_reason, 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    # Ajuste 1: En DVOL > p90 endurecer el umbral de momentum en +1.5% absoluto
    mom_req = p.mom_168h_thresh + (0.015 if dvol_high_regime else 0.0)
    if mom_168h < mom_req:
        return SignalDecision(0, "NO_UPTREND_MOMENTUM", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if z_funding < p.funding_confirm_z:
        return SignalDecision(0, "NO_FUNDING_CONVICTION", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if z_taker_ratio > p.taker_euphoria_veto_z:
        return SignalDecision(0, "TAKER_EUPHORIA_VETO", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    edge_bps = _horizon_expected_edge_bps(atr_pct_1h, p.holding_max_hours)
    req_mult = min_edge_mult_high_dvol if dvol_high_regime else min_edge_mult_normal
    if edge_bps < req_mult * round_trip_cost_bps:
        return SignalDecision(0, "INSUFFICIENT_NET_EDGE", edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    return SignalDecision(1, "M1_LONG_TREND", edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)


def evaluate_m1_short(
    mom_168h: float,
    z_funding: float,
    z_taker_ratio: float,
    atr_pct_1h: float,
    dvol_high_regime: bool,
    gates: GateSnapshot,
    params: M1TrendParams | None = None,
    round_trip_cost_bps: float = 20.0,
    min_edge_mult_normal: float = 2.50,
    min_edge_mult_high_dvol: float = 3.25,
) -> SignalDecision:
    p = params or M1TrendParams()
    sl_pct = _clamp_sl(atr_pct_1h, mult=3.0, sl_min=0.025, sl_max=0.045)
    tp_pct = 4.0 * sl_pct

    ok, gate_reason = check_structural_gates(gates)
    if not ok:
        return SignalDecision(0, gate_reason, 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    mom_req = p.mom_168h_thresh + (0.015 if dvol_high_regime else 0.0)
    if mom_168h > -mom_req:
        return SignalDecision(0, "NO_DOWNTREND_MOMENTUM", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if z_funding > -p.funding_confirm_z:
        return SignalDecision(0, "NO_BEAR_FUNDING_CONVICTION", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if z_taker_ratio < -p.taker_euphoria_veto_z:
        return SignalDecision(0, "TAKER_CAPITULATION_VETO", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    edge_bps = _horizon_expected_edge_bps(atr_pct_1h, p.holding_max_hours)
    req_mult = min_edge_mult_high_dvol if dvol_high_regime else min_edge_mult_normal
    if edge_bps < req_mult * round_trip_cost_bps:
        return SignalDecision(0, "INSUFFICIENT_NET_EDGE", edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    return SignalDecision(-1, "M1_SHORT_TREND", edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)


def evaluate_s1v2_panic_long(
    z_delta_oi: float,
    z_taker_ratio: float,
    dvol_close: float,
    absorption_long_ok: bool,
    atr_pct_1h: float,
    dvol_high_regime: bool,
    gates: GateSnapshot,
    params: S1v2PanicParams | None = None,
    round_trip_cost_bps: float = 20.0,
    min_edge_mult_normal: float = 2.50,
    min_edge_mult_high_dvol: float = 3.25,
) -> SignalDecision:
    p = params or S1v2PanicParams()
    sl_pct = _clamp_sl(atr_pct_1h, mult=2.5, sl_min=0.025, sl_max=0.045)
    tp_pct = 2.2 * sl_pct

    ok, gate_reason = check_structural_gates(gates)
    if not ok:
        return SignalDecision(0, gate_reason, 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    oi_req = p.oi_drop_z_thresh - (0.40 if dvol_high_regime else 0.0)
    if z_delta_oi > oi_req:
        return SignalDecision(0, "NO_OI_FLUSH", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if z_taker_ratio > p.taker_panic_z_thresh:
        return SignalDecision(0, "NO_TAKER_PANIC", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if dvol_close < p.dvol_min_level:
        return SignalDecision(0, "DVOL_TOO_CALM", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if not absorption_long_ok:
        return SignalDecision(0, "NO_LONG_ABSORPTION", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    edge_bps = _horizon_expected_edge_bps(atr_pct_1h, p.holding_max_hours)
    req_mult = min_edge_mult_high_dvol if dvol_high_regime else min_edge_mult_normal
    if edge_bps < req_mult * round_trip_cost_bps:
        return SignalDecision(0, "INSUFFICIENT_NET_EDGE", edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    return SignalDecision(1, "S1V2_PANIC_REVERSAL", edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
