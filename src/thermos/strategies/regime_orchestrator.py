"""Orquestador Multi-Régimen S01: 3 Especialistas (BULL / RANGE / BEAR) + Meta-Router Causal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from thermos.rl.qrsac_v3 import clip_asymmetric_weights


@dataclass(frozen=True)
class RegimeWeights:
    p_bull: float
    p_range: float
    p_bear: float
    label: str


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def compute_regime_probabilities_np(
    btc_dist_sma120: float,
    btc_dist_sma300: float,
    btc_adx_norm: float,
    bull_dd: float = 0.0,
    range_dd: float = 0.0,
    bear_dd: float = 0.0,
    enable_range: bool = True,
) -> RegimeWeights:
    """Calcula probabilidades continuas [P(Bull), P(Range), P(Bear)] 100% causales."""
    trend_score = 0.55 * (btc_dist_sma120 / 0.06) + 0.45 * (btc_dist_sma300 / 0.10)
    # ADX normalizado ~ [0..1]; en barras 4h suele moverse en [0.12..0.48]
    trend_strength = float(_sigmoid((btc_adx_norm - 0.25) / 0.06))

    s_bull = float(_sigmoid((trend_score - 0.15) * 1.4)) * (0.35 + 0.65 * trend_strength)
    s_bear = float(_sigmoid((-trend_score - 0.15) * 1.4)) * (0.35 + 0.65 * trend_strength)
    # Lateral sube cuando trend_strength es bajo o |trend_score| es pequeño
    if enable_range:
        s_range = float((1.0 - 0.70 * trend_strength) * np.exp(-0.45 * (trend_score ** 2)) + 0.12)
    else:
        s_range = 0.0

    # Freno de tendencia real: solo BEAR si BTC está debajo de ambas SMA
    if not (btc_dist_sma120 < -0.02 and btc_dist_sma300 < -0.01):
        s_bear = 0.0
    # Freno de salud secundario (si una personalidad supera 6% de DD en sombra, reduce peso a 50%)
    if bull_dd > 0.06:
        s_bull *= 0.50
    if enable_range and range_dd > 0.06:
        s_range *= 0.50
    if bear_dd > 0.06:
        s_bear *= 0.50

    tot = max(s_bull + s_range + s_bear, 1e-8)
    pb, pr, pbe = s_bull / tot, s_range / tot, s_bear / tot
    if not enable_range:
        pr = 0.0
        lbl = "BULL" if pb >= pbe else "BEAR"
    elif pb >= pr and pb >= pbe:
        lbl = "BULL"
    elif pbe >= pb and pbe >= pr:
        lbl = "BEAR"
    else:
        lbl = "RANGE"
    return RegimeWeights(p_bull=round(pb, 4), p_range=round(pr, 4), p_bear=round(pbe, 4), label=lbl)


def compute_range_specialist_weights_np(
    vwap_dist_6b: np.ndarray,
    rsi_norm_30b: np.ndarray,
    ret_6b: np.ndarray,
    z_funding_180b: np.ndarray,
    adx_norm_14b: np.ndarray,
    bb_width_norm_20b: np.ndarray,
    max_abs_weight: float = 0.60,
) -> np.ndarray:
    """Especialista RANGE (Lateral): Mean-Reversion + Funding Carry, inhibido en breakouts fuertes."""
    # Oscilador de sobreextensión (positivo = sobrecomprado -> Short; negativo = sobrevendido -> Long)
    overext = (
        0.45 * np.tanh(vwap_dist_6b / 0.025)
        + 0.35 * np.tanh((rsi_norm_30b - 0.50) / 0.10)
        + 0.20 * np.tanh(ret_6b / 0.04)
    )
    # Carry de funding: cuando funding es muy alto (+), favorece Short; cuando es muy bajo (-), favorece Long
    fund_carry = np.tanh(z_funding_180b / 1.5)
    raw = -(0.72 * overext + 0.28 * fund_carry)

    # Amortiguación cuando el mercado tiene tendencia fuerte (ADX alto) o bandas explotando
    adx_gate = 1.0 - np.clip((adx_norm_14b - 0.28) / 0.22, 0.0, 0.85)
    bb_gate = np.where(bb_width_norm_20b > 0.22, 0.45, 1.0)
    w = raw * adx_gate * bb_gate * max_abs_weight
    return np.clip(w, -max_abs_weight, max_abs_weight).astype(np.float32)


def compute_bear_specialist_weights_np(
    dist_sma120: np.ndarray,
    dist_sma300: np.ndarray,
    ret_18b: np.ndarray,
    ret_42b: np.ndarray,
    vwap_dist_6b: np.ndarray,
    rsi_norm_30b: np.ndarray,
    z_funding_180b: np.ndarray,
    obv_roc_20b: np.ndarray,
    btc_dist_sma120: float,
    btc_dist_sma300: float,
    fng_value: float = 50.0,
    max_short_weight: float = 0.75,
) -> np.ndarray:
    """Especialista BEAR (Bajista): Short tendencial + venta de rebotes con escudo anti-squeeze/capitulación."""
    n = len(dist_sma120)
    # Solo activar en mercado bajista estructural confirmado (AMBAS SMA120 y SMA300 debajo de 0)
    # Evita shortear retrocesos normales dentro de mercados alcistas (2024-2025).
    if not (btc_dist_sma120 < -0.02 and btc_dist_sma300 < -0.01):
        return np.zeros(n, dtype=np.float32)
    # Protección anti-capitulación en pánico extremo
    if fng_value <= 15.0:
        return np.zeros(n, dtype=np.float32)

    macro_bear = float(np.clip((-(0.6 * btc_dist_sma120 + 0.4 * btc_dist_sma300)) / 0.12, 0.0, 1.0))
    # Fuerza bajista individual (preferir los activos más débiles debajo de SMA120/300)
    weak_trend = np.clip(-0.55 * (dist_sma120 / 0.10) - 0.45 * (dist_sma300 / 0.18), 0.0, 1.2)
    weak_mom = np.clip(-0.5 * (ret_18b / 0.08) - 0.5 * (ret_42b / 0.15), -0.3, 1.0)
    weak_flow = np.clip(-obv_roc_20b / 1.5, -0.2, 0.8)

    # Bonus táctico por vender rebote (mean-reversion bajista dentro de bear market)
    bounce_bonus = np.clip(vwap_dist_6b / 0.03, 0.0, 0.5) + np.clip((rsi_norm_30b - 0.50) / 0.15, 0.0, 0.4)

    strength = np.clip(0.55 * weak_trend + 0.25 * np.maximum(weak_mom, 0.0) + 0.10 * np.maximum(weak_flow, 0.0) + 0.15 * bounce_bonus, 0.0, 1.0)
    w = -macro_bear * strength * max_short_weight

    # Escudo anti-short-squeeze: recorta o bloquea short si funding z < -1.5 (shorts saturados)
    squeeze_mask = np.where(z_funding_180b < -1.8, 0.0, np.where(z_funding_180b < -1.2, 0.4, 1.0))
    w = w * squeeze_mask
    # No shortear activos que ya están muy por encima de SMA120 (relativamente fuertes)
    w = np.where(dist_sma120 > 0.03, 0.0, w)
    return np.clip(w, -max_short_weight, 0.0).astype(np.float32)


def blend_multi_regime_weights(
    w_bull: np.ndarray,
    w_range: np.ndarray,
    w_bear: np.ndarray,
    regime: RegimeWeights,
    max_long: float = 2.0,
    max_short: float = 0.85,
    max_leverage: float = 2.2,
    scale_mult: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Combina y netea los 3 especialistas en un único vector objetivo [3] (evita doble comisión)."""
    w_raw = scale_mult * (
        regime.p_bull * np.asarray(w_bull, dtype=np.float32)
        + regime.p_range * np.asarray(w_range, dtype=np.float32)
        + regime.p_bear * np.asarray(w_bear, dtype=np.float32)
    )
    w_t = clip_asymmetric_weights(
        torch.tensor(w_raw, dtype=torch.float32).view(1, -1),
        max_long=max_long,
        max_short=max_short,
        max_leverage=max_leverage,
    )[0].numpy()
    meta = {
        "regime_label": regime.label,
        "p_bull": regime.p_bull,
        "p_range": regime.p_range,
        "p_bear": regime.p_bear,
        "w_bull": [round(float(x), 4) for x in w_bull],
        "w_range": [round(float(x), 4) for x in w_range],
        "w_bear": [round(float(x), 4) for x in w_bear],
        "w_net": [round(float(x), 4) for x in w_t],
    }
    return w_t, meta
