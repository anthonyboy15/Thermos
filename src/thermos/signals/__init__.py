"""Motores de decisión deterministas y compuertas estructurales k=0."""

from thermos.signals.engine_s1 import (
    S1LongParams,
    S1ShortParams,
    S2AblationParams,
    SignalDecision,
    evaluate_s1_long,
    evaluate_s1_short,
)
from thermos.signals.gates import GateSnapshot, check_structural_gates

__all__ = [
    "GateSnapshot",
    "S1LongParams",
    "S1ShortParams",
    "S2AblationParams",
    "SignalDecision",
    "check_structural_gates",
    "evaluate_s1_long",
    "evaluate_s1_short",
]
