"""Bloque 3 (#9): Universo multi-activo (3 y 6 perpetuos) y rotación Top-K para micro-capital $50 USDC."""

from __future__ import annotations

import torch

SYMBOLS_3_UNIVERSE: list[str] = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SYMBOLS_6_UNIVERSE: list[str] = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "LINKUSDT", "AVAXUSDT", "DOGEUSDT"]


def select_top_k_for_micro_capital(
    w: torch.Tensor,
    top_k: int = 2,
    min_notional_weight: float = 0.21,
    max_single_weight: float = 1.5,
) -> torch.Tensor:
    """Restringe a lo sumo a `top_k` posiciones simultáneas >= `min_notional_weight` (para $50 USDC)."""
    if w.shape[-1] <= top_k and min_notional_weight <= 0.0:
        return w
    abs_w = w.abs()
    k = min(max(1, top_k), w.shape[-1])
    _, top_idx = torch.topk(abs_w, k=k, dim=-1)
    mask = torch.zeros_like(w, dtype=torch.bool)
    mask.scatter_(1, top_idx, True)
    w_top = torch.where(mask, w, torch.zeros_like(w))

    # Re-normalizar para conservar el bruto deseado sin exceder max_single_weight
    gross_orig = abs_w.sum(dim=-1, keepdim=True)
    gross_top = w_top.abs().sum(dim=-1, keepdim=True)
    scale = torch.where(gross_top > 1e-6, gross_orig / torch.clamp(gross_top, min=1e-6), torch.ones_like(gross_top))
    w_top = torch.clamp(w_top * scale, min=-max_single_weight, max=max_single_weight)

    if min_notional_weight > 0.0:
        # Si el segundo slot cae bajo min_notional_weight, concentrar en el top-1
        w_top = torch.where(w_top.abs() >= min_notional_weight, w_top, torch.zeros_like(w_top))
        # Si todos cayeron pero gross_orig >= min_notional_weight, poner todo en el top-1
        all_zero = (w_top.abs().sum(dim=-1, keepdim=True) < 1e-6) & (gross_orig >= min_notional_weight)
        top1_idx = top_idx[:, :1]
        top1_sign = torch.sign(torch.gather(w, 1, top1_idx))
        conc1 = torch.zeros_like(w)
        conc1.scatter_(1, top1_idx, top1_sign * torch.clamp(gross_orig, max=max_single_weight))
        w_top = torch.where(all_zero, conc1, w_top)
    return w_top
