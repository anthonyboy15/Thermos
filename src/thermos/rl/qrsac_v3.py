"""QR-SAC v3 compacto: Meta-Alpha Cross-Asset Attention + Apalancamiento Asimétrico Long/Short."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from thermos.rl.qrsac_network import CrossAssetAttentionLayer
from thermos.rl.qrsac_v2 import BatchedLayerNorm, BatchedLinear

META_BASE_FEATURE_NAMES: list[str] = [
    "ret_6b",
    "ret_42b",
    "dist_sma120",
    "dist_sma300",
    "dd_from_180b_hi",
    "rvol_60b",
    "vrp_dvol_rvol",
    "z_funding_180b",
    "oi_chg_42b",
    "btc_dist_sma120",
    "btc_dist_sma300",
    "btc_lead_spread_42b",
]


def clip_asymmetric_weights(
    w: torch.Tensor,
    max_long: float = 2.0,
    max_short: float = 0.75,
    max_leverage: float = 2.5,
) -> torch.Tensor:
    """Acota cada activo asimétricamente en [-max_short, +max_long] y el bruto a <= max_leverage."""
    w_c = torch.clamp(w, min=-max_short, max=max_long)
    gross = torch.abs(w_c).sum(dim=-1, keepdim=True)
    scale = torch.clamp(max_leverage / torch.clamp(gross, min=1e-8), max=1.0)
    return w_c * scale


class CompactCrossAssetEncoder(nn.Module):
    """Encoder compacto (~18k params totales en red) sobre señales Meta-Alpha + Atención Cross-Asset."""

    def __init__(
        self,
        n_assets: int = 3,
        n_features: int = 14,
        d_model: int = 32,
        n_heads: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.n_features = n_features
        self.d_model = d_model
        self.port_dim = n_assets + 5
        self.out_dim = n_assets * d_model + self.port_dim  # 3*32 + 8 = 104

        self.proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.asset_emb = nn.Parameter(torch.randn(1, n_assets, d_model) * 0.02)
        self.attn = CrossAssetAttentionLayer(d_model, n_heads=n_heads, dropout=dropout)
        self.out_norm = nn.LayerNorm(n_assets * d_model)

    def forward(self, market_win: torch.Tensor, port_state: torch.Tensor) -> torch.Tensor:
        # market_win: [B, L, N, F] -> usar barra más reciente t (resumen multi-escala causal)
        x = market_win[:, -1, :, :]  # [B, N, F]
        h = self.proj(x) + self.asset_emb  # [B, N, d_model]
        h = self.attn(h)
        flat = self.out_norm(h.reshape(x.shape[0], self.n_assets * self.d_model))
        return torch.cat([flat, port_state.to(flat.dtype)], dim=-1)


class AsymmetricLeverageActor(nn.Module):
    """Actor 7-Way Simplex [Cash, L_1..3, S_1..3] x Apalancamiento Flexible [-max_short, +max_long]."""

    def __init__(
        self,
        n_assets: int = 3,
        n_features: int = 14,
        d_model: int = 32,
        hidden_dim: int = 128,
        max_long: float = 2.0,
        max_short: float = 0.75,
        max_leverage: float = 2.5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.act_dim = 2 * n_assets + 1  # [u_L1..3, u_S1..3, u_lev]
        self.crit_act_dim = 2 * n_assets + 2  # [p_cash, p_L1..3, p_S1..3, g]
        self.max_long = float(max_long)
        self.max_short = float(max_short)
        self.max_leverage = float(max_leverage)

        self.encoder = CompactCrossAssetEncoder(
            n_assets=n_assets,
            n_features=n_features,
            d_model=d_model,
            dropout=dropout,
        )
        self.trunk = nn.Sequential(
            nn.Linear(self.encoder.out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, self.act_dim)
        nn.init.zeros_(self.mu_head.bias)
        self.log_std_head = nn.Linear(hidden_dim, self.act_dim)

    def _map_simplex_to_weights(self, probs: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        p_long = probs[:, 1 : 1 + self.n_assets]
        p_short = probs[:, 1 + self.n_assets :]
        lev_flex = 0.50 + max(self.max_leverage - 0.50, 0.0) * g
        w_raw = (p_long - p_short) * lev_flex
        return clip_asymmetric_weights(
            w_raw,
            max_long=self.max_long,
            max_short=self.max_short,
            max_leverage=self.max_leverage,
        )

    def forward(
        self, market_win: torch.Tensor, port_state: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.encoder(market_win, port_state)
        h = self.trunk(feat)
        mu = torch.clamp(self.mu_head(h).float(), -6.0, 6.0)
        log_std = torch.clamp(self.log_std_head(h).float(), -5.0, 1.0)
        std = torch.exp(log_std)

        if deterministic:
            u = mu
        else:
            dist = torch.distributions.Normal(mu, std)
            u = dist.rsample()

        u_ls = u[:, : 2 * self.n_assets]
        u_lev = u[:, 2 * self.n_assets :]
        logits = torch.cat([torch.zeros_like(u_ls[:, :1]), u_ls], dim=-1)
        probs = F.softmax(logits, dim=-1)
        g = torch.sigmoid(u_lev)
        a_squashed = torch.cat([probs, g], dim=-1)
        w_target = self._map_simplex_to_weights(probs, g)

        if deterministic:
            log_prob = torch.zeros(w_target.shape[0], device=w_target.device, dtype=torch.float32)
        else:
            dist = torch.distributions.Normal(mu, std)
            log_p_u = dist.log_prob(u).sum(dim=-1)
            log_det_simplex = torch.log(torch.clamp(probs, min=1e-7)).sum(dim=-1)
            log_det_sig = torch.log(torch.clamp(g * (1.0 - g), min=1e-6)).sum(dim=-1)
            log_prob = log_p_u - log_det_simplex - log_det_sig

        return w_target, a_squashed, log_prob

    @torch.no_grad()
    def act_deterministic(
        self, market_win: torch.Tensor, port_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_target, a_squashed, _ = self.forward(market_win, port_state, deterministic=True)
        return w_target, a_squashed


class CompactBatchedCriticEnsemble(nn.Module):
    """M=4 críticos distribucionales compactos y batched (bmm) para señales Meta-Alpha."""

    def __init__(
        self,
        n_assets: int = 3,
        n_features: int = 14,
        d_model: int = 32,
        hidden_dim: int = 128,
        n_critics: int = 4,
        n_quantiles: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_critics = n_critics
        self.n_quantiles = n_quantiles
        self.encoder = CompactCrossAssetEncoder(
            n_assets=n_assets,
            n_features=n_features,
            d_model=d_model,
            dropout=dropout,
        )
        in_dim = self.encoder.out_dim + (2 * n_assets + 2)
        self.fc1 = BatchedLinear(n_critics, in_dim, hidden_dim)
        self.ln1 = BatchedLayerNorm(n_critics, hidden_dim)
        self.fc2 = BatchedLinear(n_critics, hidden_dim, hidden_dim)
        self.ln2 = BatchedLayerNorm(n_critics, hidden_dim)
        self.fc3 = BatchedLinear(n_critics, hidden_dim, n_quantiles)
        self.drop = nn.Dropout(dropout)

    def encode(self, market_win: torch.Tensor, port_state: torch.Tensor) -> torch.Tensor:
        return self.encoder(market_win, port_state)

    def forward_from_enc(self, enc: torch.Tensor, a_squashed: torch.Tensor) -> torch.Tensor:
        x = torch.cat([enc, a_squashed.to(enc.dtype)], dim=-1)
        xm = x.unsqueeze(0).expand(self.n_critics, -1, -1)
        h = self.drop(F.silu(self.ln1(self.fc1(xm))))
        h = self.drop(F.silu(self.ln2(self.fc2(h))))
        q = self.fc3(h).float()
        return q.transpose(0, 1)

    def forward(
        self, market_win: torch.Tensor, port_state: torch.Tensor, a_squashed: torch.Tensor
    ) -> torch.Tensor:
        enc = self.encode(market_win, port_state)
        return self.forward_from_enc(enc, a_squashed)


def make_cash_action(a_squashed: torch.Tensor) -> torch.Tensor:
    """Construye la acción canónica 100% USDC Cash [p_cash=1.0, p_L=0, p_S=0, g=0]."""
    cash = torch.zeros_like(a_squashed)
    cash[:, 0] = 1.0
    return cash
