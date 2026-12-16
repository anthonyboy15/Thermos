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
    """Actor continuo Tanh-Squashed Asimétrico 3D [-max_short, +max_long] con límite bruto <= max_leverage."""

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
        self.act_dim = n_assets
        self.crit_act_dim = n_assets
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

    def _map_tanh_to_weights(self, a_squashed: torch.Tensor) -> torch.Tensor:
        w_raw = torch.where(a_squashed >= 0.0, a_squashed * self.max_long, a_squashed * self.max_short)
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
        mu = torch.clamp(self.mu_head(h).float(), -4.0, 4.0)
        log_std = torch.clamp(self.log_std_head(h).float(), -4.0, 0.5)
        std = torch.exp(log_std)

        if deterministic:
            u = mu
        else:
            dist = torch.distributions.Normal(mu, std)
            u = dist.rsample()

        a_squashed = torch.tanh(u)
        w_target = self._map_tanh_to_weights(a_squashed)

        if deterministic:
            log_prob = torch.zeros(w_target.shape[0], device=w_target.device, dtype=torch.float32)
        else:
            dist = torch.distributions.Normal(mu, std)
            log_prob = (
                dist.log_prob(u) - torch.log(torch.clamp(1.0 - a_squashed * a_squashed, min=1e-6))
            ).sum(dim=-1)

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
        in_dim = self.encoder.out_dim + n_assets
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
    """Construye la acción canónica 100% USDC Cash (vector cero en espacio tanh 3D)."""
    return torch.zeros_like(a_squashed)


def compute_tqc_certainty_scale(q_act: torch.Tensor, q_cash: torch.Tensor) -> torch.Tensor:
    """Escala de certidumbre TQC en {0} U [0.40, 1.0] mediante ventaja media sobre Cash y acuerdo epistémico."""
    val_act_m = q_act.float().mean(dim=-1)
    val_cash_m = q_cash.float().mean(dim=-1)
    advantage = (val_act_m - val_cash_m).mean(dim=-1)
    disagreement = val_act_m.std(dim=-1, unbiased=False) if val_act_m.shape[1] > 1 else torch.zeros_like(advantage)
    agreement = torch.exp(-disagreement / 3.0)
    raw_cert = torch.clamp(torch.sigmoid(advantage + 0.5) * agreement, min=0.40, max=1.0)
    return torch.where(advantage > -0.15, raw_cert, torch.zeros_like(raw_cert))
