"""QR-SAC v2 vectorizado: TCN+Atención v2, Predicción Auxiliar, Críticos Batched (bmm) y Apalancamiento Flexible."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from thermos.rl.gpu_portfolio_env_v2 import clip_signed_weights
from thermos.rl.qrsac_network import CausalConvBlock, CrossAssetAttentionLayer


class MarketAttentionEncoderV2(nn.Module):
    """Encoder v2: TCN causal por activo + 2 capas Cross-Asset Attention."""

    def __init__(
        self,
        n_assets: int = 3,
        n_features: int = 42,
        lookback: int = 24,
        d_model: int = 96,
        n_heads: int = 4,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.n_features = n_features
        self.lookback = lookback
        self.d_model = d_model
        self.port_dim = n_assets + 5
        self.out_dim = n_assets * d_model + self.port_dim

        self.in_proj = nn.Conv1d(n_features, d_model, kernel_size=1)
        self.tcn = nn.Sequential(
            CausalConvBlock(d_model, kernel_size=3, dilation=1, dropout=dropout),
            CausalConvBlock(d_model, kernel_size=3, dilation=2, dropout=dropout),
            CausalConvBlock(d_model, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.asset_emb = nn.Parameter(torch.randn(1, n_assets, d_model) * 0.02)
        self.attn_layers = nn.ModuleList(
            [
                CrossAssetAttentionLayer(d_model, n_heads=n_heads, dropout=dropout),
                CrossAssetAttentionLayer(d_model, n_heads=n_heads, dropout=dropout),
            ]
        )
        self.out_norm = nn.LayerNorm(n_assets * d_model)

    def encode_assets(self, market_win: torch.Tensor) -> torch.Tensor:
        # market_win: [B, L, N, F] -> [B, N, d_model]
        bsz, seq_len, n_assets, n_feat = market_win.shape
        x = market_win.permute(0, 2, 3, 1).reshape(bsz * n_assets, n_feat, seq_len)
        x = self.in_proj(x)
        x = self.tcn(x)
        x_last = x[:, :, -1].reshape(bsz, n_assets, self.d_model)
        x_assets = x_last + self.asset_emb
        for layer in self.attn_layers:
            x_assets = layer(x_assets)
        return x_assets

    def combine_assets_port(self, x_assets: torch.Tensor, port_state: torch.Tensor) -> torch.Tensor:
        bsz = x_assets.shape[0]
        flat = self.out_norm(x_assets.reshape(bsz, self.n_assets * self.d_model))
        return torch.cat([flat, port_state.to(flat.dtype)], dim=-1)

    def forward(self, market_win: torch.Tensor, port_state: torch.Tensor) -> torch.Tensor:
        x_assets = self.encode_assets(market_win)
        return self.combine_assets_port(x_assets, port_state)


class AuxiliaryForecastHead(nn.Module):
    """Cabeza multi-tarea por activo que pronostica [ret_6b, ret_18b, vol_18b] (solo Train)."""

    def __init__(self, d_model: int = 96, n_targets: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_targets),
        )

    def forward(self, x_assets: torch.Tensor) -> torch.Tensor:
        # x_assets: [B, N, d_model] -> [B, N, 3] en float32
        return self.net(x_assets).float()


class SignedLeverageActor(nn.Module):
    """Política Long/Short/Cash con apalancamiento flexible en [-max_lev, +max_lev]."""

    def __init__(
        self,
        n_assets: int = 3,
        n_features: int = 42,
        lookback: int = 24,
        d_model: int = 96,
        hidden_dim: int = 384,
        max_leverage: float = 3.0,
        max_asset_weight: float = 2.0,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.act_dim = n_assets + 1  # [dir_1..N, lev_scalar]
        self.max_leverage = float(max_leverage)
        self.max_asset_weight = float(max_asset_weight)

        self.encoder = MarketAttentionEncoderV2(
            n_assets=n_assets,
            n_features=n_features,
            lookback=lookback,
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

    def _map_squashed_to_weights(self, d: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        lev = g * self.max_leverage
        norm = torch.clamp(torch.abs(d).sum(dim=-1, keepdim=True), min=0.5)
        w_raw = (d / norm) * lev
        return clip_signed_weights(w_raw, max_leverage=self.max_leverage, max_asset_weight=self.max_asset_weight)

    def forward(
        self, market_win: torch.Tensor, port_state: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retorna (w_target [B, N], a_squashed [B, N+1], log_prob [B])."""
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

        u_dir = u[:, : self.n_assets]
        u_lev = u[:, self.n_assets :]
        d = torch.tanh(u_dir)
        g = torch.sigmoid(u_lev)
        a_squashed = torch.cat([d, g], dim=-1)
        w_target = self._map_squashed_to_weights(d, g)

        if deterministic:
            log_prob = torch.zeros(w_target.shape[0], device=w_target.device, dtype=torch.float32)
        else:
            dist = torch.distributions.Normal(mu, std)
            log_p_u = dist.log_prob(u).sum(dim=-1)
            # Jacobiano estable tanh(u_dir) y sigmoid(u_lev)
            log_det_tanh = (2.0 * (math.log(2.0) - u_dir - F.softplus(-2.0 * u_dir))).sum(dim=-1)
            log_det_sig = torch.log(torch.clamp(g * (1.0 - g), min=1e-6)).sum(dim=-1)
            log_prob = log_p_u - log_det_tanh - log_det_sig

        return w_target, a_squashed, log_prob

    @torch.no_grad()
    def act_deterministic(
        self, market_win: torch.Tensor, port_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_target, a_squashed, _ = self.forward(market_win, port_state, deterministic=True)
        return w_target, a_squashed


class BatchedLinear(nn.Module):
    """Capa lineal vectorizada sobre M modelos en paralelo vía torch.bmm."""

    def __init__(self, n_models: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.n_models = n_models
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(n_models, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(n_models, 1, out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        for m in range(self.n_models):
            nn.init.kaiming_uniform_(self.weight[m].t(), a=math.sqrt(5))
            nn.init.uniform_(self.bias[m], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [M, B, in_features] -> [M, B, out_features]
        return torch.bmm(x, self.weight) + self.bias


class BatchedLayerNorm(nn.Module):
    """LayerNorm independiente por cada uno de los M críticos batched."""

    def __init__(self, n_models: int, features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.features = features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_models, 1, features))
        self.bias = nn.Parameter(torch.zeros(n_models, 1, features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [M, B, H]
        normed = F.layer_norm(x, (self.features,), eps=self.eps)
        return normed * self.weight + self.bias


class BatchedQuantileCriticEnsemble(nn.Module):
    """M=4 críticos distribucionales batched (bmm, sin loops en Python) + cabeza auxiliar."""

    def __init__(
        self,
        n_assets: int = 3,
        n_features: int = 42,
        lookback: int = 24,
        d_model: int = 96,
        hidden_dim: int = 384,
        n_critics: int = 4,
        n_quantiles: int = 32,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_critics = n_critics
        self.n_quantiles = n_quantiles
        self.encoder = MarketAttentionEncoderV2(
            n_assets=n_assets,
            n_features=n_features,
            lookback=lookback,
            d_model=d_model,
            dropout=dropout,
        )
        self.aux_head = AuxiliaryForecastHead(d_model=d_model, n_targets=3)
        in_dim = self.encoder.out_dim + (n_assets + 1)

        self.fc1 = BatchedLinear(n_critics, in_dim, hidden_dim)
        self.ln1 = BatchedLayerNorm(n_critics, hidden_dim)
        self.fc2 = BatchedLinear(n_critics, hidden_dim, hidden_dim)
        self.ln2 = BatchedLayerNorm(n_critics, hidden_dim)
        self.fc3 = BatchedLinear(n_critics, hidden_dim, n_quantiles)
        self.drop = nn.Dropout(dropout)

    def encode_with_aux(
        self, market_win: torch.Tensor, port_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_assets = self.encoder.encode_assets(market_win)
        enc = self.encoder.combine_assets_port(x_assets, port_state)
        aux_pred = self.aux_head(x_assets)
        return enc, aux_pred

    def forward_from_enc(self, enc: torch.Tensor, a_squashed: torch.Tensor) -> torch.Tensor:
        x = torch.cat([enc, a_squashed.to(enc.dtype)], dim=-1)  # [B, in_dim]
        xm = x.unsqueeze(0).expand(self.n_critics, -1, -1)  # [M, B, in_dim]
        h = self.drop(F.silu(self.ln1(self.fc1(xm))))
        h = self.drop(F.silu(self.ln2(self.fc2(h))))
        q = self.fc3(h).float()  # [M, B, K]
        return q.transpose(0, 1)  # [B, M, K]

    def forward(
        self, market_win: torch.Tensor, port_state: torch.Tensor, a_squashed: torch.Tensor
    ) -> torch.Tensor:
        enc = self.encoder(market_win, port_state)
        return self.forward_from_enc(enc, a_squashed)


def compute_certainty_scale(
    q_act: torch.Tensor,
    q_cash: torch.Tensor | None = None,
    cvar_alpha: float = 0.20,
    mean_weight: float = 0.60,
) -> torch.Tensor:
    """Escala de certidumbre c in {0} U [0.35, 1] vía ventaja sobre Cash y acuerdo entre críticos."""
    q = q_act.float()
    cvar_k = max(1, int(cvar_alpha * q.shape[-1]))
    q_sorted, _ = torch.sort(q, dim=-1)
    val_act_m = mean_weight * q.mean(dim=-1) + (1.0 - mean_weight) * q_sorted[..., :cvar_k].mean(dim=-1)  # [B, M]

    if q_cash is not None:
        qc = q_cash.float()
        qc_sorted, _ = torch.sort(qc, dim=-1)
        val_cash_m = mean_weight * qc.mean(dim=-1) + (1.0 - mean_weight) * qc_sorted[..., :cvar_k].mean(dim=-1)
        advantage = (val_act_m - val_cash_m).mean(dim=-1)
    else:
        advantage = val_act_m.mean(dim=-1)

    disagreement = val_act_m.std(dim=-1, unbiased=False) if val_act_m.shape[1] > 1 else torch.zeros_like(advantage)
    agreement = torch.exp(-disagreement / 2.0)
    raw_cert = torch.clamp(torch.sigmoid(advantage + 0.5) * agreement, min=0.35, max=1.0)
    return torch.where(advantage > -0.15, raw_cert, torch.zeros_like(raw_cert))
