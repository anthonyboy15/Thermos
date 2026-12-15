"""Motor de señal THERMOS-S1: Long Reversal y Short Squeeze separados + ablación S2 zero-shot."""

from __future__ import annotations

from dataclasses import dataclass

from thermos.signals.gates import GateSnapshot, check_structural_gates


@dataclass(frozen=True)
class S1LongParams:
    oi_drop_z_thresh: float = -2.20
    funding_z_thresh: float = -1.50
    taker_ratio_recover_z_thresh: float = -0.50
    holding_max_hours: int = 48
    require_absorption_candle: bool = True


@dataclass(frozen=True)
class S1ShortParams:
    oi_drop_z_thresh: float = -2.20
    funding_z_thresh: float = 1.50
    taker_ratio_fade_z_thresh: float = 0.50
    holding_max_hours: int = 48
    require_absorption_candle: bool = True


@dataclass(frozen=True)
class S2AblationParams:
    enabled: bool = False
    attention_euphoria_z_veto: float = 1.96
    factual_shock_tone_veto: float = -2.50


@dataclass(frozen=True)
class SignalDecision:
    direction: int  # +1 Long, -1 Short, 0 Flat
    reason: str
    expected_edge_bps: float
    stop_loss_pct: float
    take_profit_pct: float
    holding_max_hours: int
    dvol_high_regime: bool


def _compute_sl_pct(atr_pct: float, sl_min: float = 0.020, sl_max: float = 0.045) -> float:
    return max(sl_min, min(sl_max, 1.5 * atr_pct))


def evaluate_s1_long(
    z_delta_oi: float,
    z_funding: float,
    z_taker_ratio: float,
    absorption_long_ok: bool,
    atr_pct: float,
    dvol_high_regime: bool,
    gates: GateSnapshot,
    params: S1LongParams | None = None,
    s2: S2AblationParams | None = None,
    z_attention: float = 0.0,
    z_sentiment_ortho: float = 0.0,
    round_trip_cost_bps: float = 20.0,
    dvol_high_z_penalty: float = 0.50,
    min_edge_mult_normal: float = 2.50,
    min_edge_mult_high_dvol: float = 3.25,
    expected_atr_capture_ratio: float = 0.50,
) -> SignalDecision:
    """Evalúa setup independiente S1 Long Reversal tras purga bajista."""
    p = params or S1LongParams()
    sl_pct = _compute_sl_pct(atr_pct)
    tp_pct = 2.2 * sl_pct

    ok, gate_reason = check_structural_gates(gates)
    if not ok:
        return SignalDecision(0, gate_reason, 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    # Ajuste 1: En DVOL > p90 endurecer umbrales en lugar de recortar el riesgo monetario r
    oi_thresh = p.oi_drop_z_thresh - (dvol_high_z_penalty if dvol_high_regime else 0.0)
    fund_thresh = p.funding_z_thresh - (0.5 * dvol_high_z_penalty if dvol_high_regime else 0.0)

    if z_delta_oi > oi_thresh:
        return SignalDecision(0, "NO_OI_FLUSH", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if z_funding > fund_thresh:
        return SignalDecision(0, "FUNDING_NOT_DEPRESSED", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if z_taker_ratio < p.taker_ratio_recover_z_thresh:
        return SignalDecision(0, "TAKER_SELLING_UNABATED", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if p.require_absorption_candle and not absorption_long_ok:
        return SignalDecision(0, "NO_LONG_ABSORPTION", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    if s2 and s2.enabled:
        if z_attention > s2.attention_euphoria_z_veto:
            return SignalDecision(0, "S2_RETAIL_ATTENTION_VETO", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
        if z_sentiment_ortho < s2.factual_shock_tone_veto:
            return SignalDecision(0, "S2_SHOCK_TONE_VETO", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    # Filtro 100% causal basado únicamente en ATR móvil causal (sin constantes mágicas ni estadísticas globales)
    expected_edge_bps = expected_atr_capture_ratio * (atr_pct * 10_000.0)
    req_mult = min_edge_mult_high_dvol if dvol_high_regime else min_edge_mult_normal
    if expected_edge_bps < req_mult * round_trip_cost_bps:
        return SignalDecision(0, "INSUFFICIENT_NET_EDGE", expected_edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    return SignalDecision(1, "S1_LONG_REVERSAL", expected_edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)


def evaluate_s1_short(
    z_delta_oi: float,
    z_funding: float,
    z_taker_ratio: float,
    absorption_short_ok: bool,
    atr_pct: float,
    dvol_high_regime: bool,
    gates: GateSnapshot,
    params: S1ShortParams | None = None,
    s2: S2AblationParams | None = None,
    z_attention: float = 0.0,
    z_sentiment_ortho: float = 0.0,
    round_trip_cost_bps: float = 20.0,
    dvol_high_z_penalty: float = 0.50,
    min_edge_mult_normal: float = 2.50,
    min_edge_mult_high_dvol: float = 3.25,
    expected_atr_capture_ratio: float = 0.50,
) -> SignalDecision:
    """Evalúa setup independiente S1 Short Squeeze Exhaustion tras purga de cortos."""
    p = params or S1ShortParams()
    sl_pct = _compute_sl_pct(atr_pct)
    tp_pct = 2.2 * sl_pct

    ok, gate_reason = check_structural_gates(gates)
    if not ok:
        return SignalDecision(0, gate_reason, 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    oi_thresh = p.oi_drop_z_thresh - (dvol_high_z_penalty if dvol_high_regime else 0.0)
    fund_thresh = p.funding_z_thresh + (0.5 * dvol_high_z_penalty if dvol_high_regime else 0.0)

    if z_delta_oi > oi_thresh:
        return SignalDecision(0, "NO_OI_FLUSH", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if z_funding < fund_thresh:
        return SignalDecision(0, "FUNDING_NOT_OVERHEATED", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if z_taker_ratio > p.taker_ratio_fade_z_thresh:
        return SignalDecision(0, "TAKER_BUYING_UNABATED", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
    if p.require_absorption_candle and not absorption_short_ok:
        return SignalDecision(0, "NO_SHORT_ABSORPTION", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    if s2 and s2.enabled:
        # Si el sentimiento ortogonalizado sigue fuertemente positivo sin exceso de atención retail, evitar short
        if z_sentiment_ortho > 2.0 and z_attention < 1.0:
            return SignalDecision(0, "S2_FUNDAMENTAL_STRENGTH_VETO", 0.0, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    # Filtro 100% causal basado únicamente en ATR móvil causal (sin constantes mágicas ni estadísticas globales)
    expected_edge_bps = expected_atr_capture_ratio * (atr_pct * 10_000.0)
    req_mult = min_edge_mult_high_dvol if dvol_high_regime else min_edge_mult_normal
    if expected_edge_bps < req_mult * round_trip_cost_bps:
        return SignalDecision(0, "INSUFFICIENT_NET_EDGE", expected_edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)

    return SignalDecision(-1, "S1_SHORT_SQUEEZE_EXHAUSTION", expected_edge_bps, sl_pct, tp_pct, p.holding_max_hours, dvol_high_regime)
