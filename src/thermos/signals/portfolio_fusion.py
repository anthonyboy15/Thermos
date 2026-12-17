"""Motor unificado Bloque 1: Vol-Targeting causal, Freno DD, Concentración $50 USDC y Ballenas CEX."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from thermos.rl.qrsac_v3 import clip_asymmetric_weights


@dataclass(frozen=True)
class Block1RiskConfig:
    max_long: float = 2.0
    max_short: float = 0.75
    max_leverage: float = 2.5
    target_ann_vol: float = 0.45
    vol_scale_min: float = 0.65
    vol_scale_max: float = 1.45
    dd_brake_start: float = 0.10
    dd_brake_full: float = 0.20
    dd_brake_min_scale: float = 0.45
    whale_tilt_strength: float = 0.25
    whale_z_threshold: float = 1.0


def apply_vol_target_and_dd_brake(
    w: torch.Tensor,
    rvol_60b: torch.Tensor,
    current_dd: torch.Tensor,
    cfg: Block1RiskConfig | None = None,
) -> torch.Tensor:
    """Escala pesos causalmente por objetivo de volatilidad y freno progresivo de drawdown."""
    c = cfg or Block1RiskConfig()
    # rvol_60b: [B, N] o [B, 1]; usamos volatilidad media del portafolio/activos como escala de presupuesto de riesgo
    port_vol = torch.clamp(rvol_60b.mean(dim=-1, keepdim=True), min=0.15, max=2.50)
    vol_scale = torch.clamp(c.target_ann_vol / port_vol, min=c.vol_scale_min, max=c.vol_scale_max)

    dd = current_dd.view(-1, 1)
    dd_span = max(c.dd_brake_full - c.dd_brake_start, 1e-6)
    dd_frac = torch.clamp((dd - c.dd_brake_start) / dd_span, min=0.0, max=1.0)
    dd_scale = 1.0 - dd_frac * (1.0 - c.dd_brake_min_scale)

    w_scaled = w * vol_scale * dd_scale
    return clip_asymmetric_weights(
        w_scaled,
        max_long=c.max_long,
        max_short=c.max_short,
        max_leverage=c.max_leverage,
    )


def apply_whale_divergence_tilt(
    w: torch.Tensor,
    z_whale_div: torch.Tensor,
    btc_sma120: torch.Tensor,
    cfg: Block1RiskConfig | None = None,
) -> torch.Tensor:
    """Modula pesos con divergencia causal Ballenas vs. Retail confirmada por tendencia macro."""
    c = cfg or Block1RiskConfig()
    # Si ballenas están muy largas vs retail (z > thr) -> refuerza Long o recorta Short
    # Si retail está eufórico vs ballenas (z < -thr) en tendencia bajista -> refuerza Short / recorta Long
    excess = torch.clamp(z_whale_div.abs() - c.whale_z_threshold, min=0.0, max=2.0) / 2.0
    dir_whale = torch.sign(z_whale_div)
    # Solo permite refuerzo Short contra retail si BTC <= SMA120 (evita short-squeeze en bull parabólico)
    allow_bear = (btc_sma120 <= 0.0).to(w.dtype)
    allow_bull = (btc_sma120 >= -0.05).to(w.dtype)

    tilt_dir = torch.where(dir_whale > 0.0, dir_whale * allow_bull, dir_whale * allow_bear)
    tilt = c.whale_tilt_strength * excess * tilt_dir

    # Multiplicador alineado con dirección de w, más pequeño impulso direccional si w != 0
    aligned = (w * tilt_dir) > 0.0
    opposed = (w * tilt_dir) < 0.0
    mult = torch.ones_like(w)
    mult = torch.where(aligned, 1.0 + 0.50 * excess, mult)
    mult = torch.where(opposed, torch.clamp(1.0 - 0.50 * excess, min=0.25), mult)
    w_tilted = w * mult + torch.where(w.abs() > 0.05, 0.25 * tilt, torch.zeros_like(w))
    return clip_asymmetric_weights(
        w_tilted,
        max_long=c.max_long,
        max_short=c.max_short,
        max_leverage=c.max_leverage,
    )


def concentrate_for_min_notional(
    w: torch.Tensor,
    min_notional_weight: float,
    max_single_weight: float = 1.5,
) -> torch.Tensor:
    """Para cuentas de $50 USDC (min $10.50), concentra exposición fragmentada en el activo líder."""
    if min_notional_weight <= 0.0:
        return w
    gross = w.abs().sum(dim=-1, keepdim=True)
    max_abs, max_idx = w.abs().max(dim=-1, keepdim=True)
    need_conc = (gross >= min_notional_weight) & (max_abs < min_notional_weight)
    conc_w = torch.zeros_like(w)
    top_sign = torch.sign(torch.gather(w, 1, max_idx))
    conc_w.scatter_(1, max_idx, top_sign * torch.clamp(gross, max=max_single_weight))
    return torch.where(need_conc, conc_w, w)
