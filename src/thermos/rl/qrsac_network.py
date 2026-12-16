"""Arquitectura QR-SAC / CVaR-SAC con TCN Causal + Atención Cross-Asset y Replay Buffer en VRAM."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConvBlock(nn.Module):
    """Bloque TCN 1D estrictamente causal (solo padding izquierdo) con conexión residual."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*N, C, L]
        h = F.pad(x, (self.left_pad, 0))
        h = self.conv(h)
        h = h.transpose(1, 2)  # [B*N, L, C]
        h = self.norm(h)
        h = F.gelu(h)
        h = self.drop(h)
        h = h.transpose(1, 2)
        return x + h


class CrossAssetAttentionLayer(nn.Module):
    """Bloque pre-LayerNorm de Multi-Head Self-Attention entre activos."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, d_model]
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class MarketAttentionEncoder(nn.Module):
    """Encoder compartido por activo: TCN causal + 2 capas de Atención Cross-Asset."""

    def __init__(
        self,
        n_assets: int = 3,
        n_features: int = 30,
        lookback: int = 24,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.05,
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

    def forward(self, market_win: torch.Tensor, port_state: torch.Tensor) -> torch.Tensor:
        # market_win: [B, L, N, F], port_state: [B, N+4]
        bsz, seq_len, n_assets, n_feat = market_win.shape
        x = market_win.permute(0, 2, 3, 1).reshape(bsz * n_assets, n_feat, seq_len)
        x = self.in_proj(x)
        x = self.tcn(x)
        x_last = x[:, :, -1].reshape(bsz, n_assets, self.d_model)
        x_assets = x_last + self.asset_emb
        for layer in self.attn_layers:
            x_assets = layer(x_assets)
        flat = self.out_norm(x_assets.reshape(bsz, n_assets * self.d_model))
        return torch.cat([flat, port_state.to(flat.dtype)], dim=-1)


class SimplexActor(nn.Module):
    """Política estocástica Logistic-Normal sobre el simplex [Cash, Asset_1..N] sin degeneración."""

    def __init__(
        self,
        n_assets: int = 3,
        n_features: int = 30,
        lookback: int = 24,
        d_model: int = 64,
        hidden_dim: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.encoder = MarketAttentionEncoder(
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
        self.mu_head = nn.Linear(hidden_dim, n_assets)
        self.log_std_head = nn.Linear(hidden_dim, n_assets)

    def forward(
        self, market_win: torch.Tensor, port_state: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(market_win, port_state)
        h = self.trunk(feat)
        mu = torch.clamp(self.mu_head(h).float(), -8.0, 8.0)
        log_std = torch.clamp(self.log_std_head(h).float(), -5.0, 1.5)
        std = torch.exp(log_std)

        if deterministic:
            z = mu
        else:
            dist = torch.distributions.Normal(mu, std)
            z = dist.rsample()

        # Logit fijo z_cash = 0.0 para anclar el simplex (Aitchison ALR^-1)
        logits = torch.cat([torch.zeros_like(z[:, :1]), z], dim=-1)
        weights = F.softmax(logits, dim=-1)

        if deterministic:
            log_prob = torch.zeros(weights.shape[0], device=weights.device, dtype=torch.float32)
        else:
            dist = torch.distributions.Normal(mu, std)
            log_p_z = dist.log_prob(z).sum(dim=-1)
            # Jacobiano exacto Logistic-Normal: |det dw/dz| = prod_{i=0..N} w_i
            log_det = torch.log(torch.clamp(weights, min=1e-7)).sum(dim=-1)
            log_prob = log_p_z - log_det

        return weights, log_prob

    @torch.no_grad()
    def act_deterministic(self, market_win: torch.Tensor, port_state: torch.Tensor) -> torch.Tensor:
        weights, _ = self.forward(market_win, port_state, deterministic=True)
        return weights


class QuantileCriticEnsemble(nn.Module):
    """Ensamble de M=4 críticos distribucionales (K=32 quantiles) con LayerNorm + SiLU + Dropout."""

    def __init__(
        self,
        n_assets: int = 3,
        n_features: int = 30,
        lookback: int = 24,
        d_model: int = 64,
        hidden_dim: int = 256,
        n_critics: int = 4,
        n_quantiles: int = 32,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_critics = n_critics
        self.n_quantiles = n_quantiles
        self.encoder = MarketAttentionEncoder(
            n_assets=n_assets,
            n_features=n_features,
            lookback=lookback,
            d_model=d_model,
            dropout=dropout,
        )
        in_dim = self.encoder.out_dim + (n_assets + 1)
        self.critics = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, n_quantiles),
                )
                for _ in range(n_critics)
            ]
        )

    def encode(self, market_win: torch.Tensor, port_state: torch.Tensor) -> torch.Tensor:
        return self.encoder(market_win, port_state)

    def forward_from_enc(self, enc: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([enc, action.to(enc.dtype)], dim=-1)
        qs = [head(x).float() for head in self.critics]
        return torch.stack(qs, dim=1)  # [B, M, K]

    def forward(
        self, market_win: torch.Tensor, port_state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_from_enc(self.encode(market_win, port_state), action)


def quantile_huber_loss(
    pred_quantiles: torch.Tensor,
    target_quantiles: torch.Tensor,
    taus: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Calcula la pérdida Quantile Huber en float32.

    pred_quantiles: [B, M, K]
    target_quantiles: [B, K]
    taus: [K] con puntos medios (0.5..K-0.5)/K
    """
    pred = pred_quantiles.float()
    target = target_quantiles.float().unsqueeze(1).unsqueeze(2)  # [B, 1, 1, K]
    pred_exp = pred.unsqueeze(-1)  # [B, M, K, 1]
    td_err = target - pred_exp  # [B, M, K_pred, K_target]

    abs_err = td_err.abs()
    huber = torch.where(
        abs_err <= kappa,
        0.5 * (td_err**2),
        kappa * (abs_err - 0.5 * kappa),
    ) / max(kappa, 1e-6)

    tau_exp = taus.float().view(1, 1, -1, 1)
    quantile_weight = torch.abs(tau_exp - (td_err < 0.0).to(torch.float32))
    loss = (quantile_weight * huber).mean(dim=-1).sum(dim=-1).mean()
    return loss


def compute_risk_averse_q(
    quantiles: torch.Tensor, cvar_alpha: float = 0.20, mean_weight: float = 0.60
) -> torch.Tensor:
    """Combina esperanza y CVaR inferior (0.6*E[Z] + 0.4*CVaR_0.20(Z)) + penalización epistémica."""
    # quantiles: [B, M, K]
    q = quantiles.float()
    k = q.shape[-1]
    cvar_k = max(1, int(cvar_alpha * k))
    q_sorted, _ = torch.sort(q, dim=-1)
    q_mean = q.mean(dim=-1)  # [B, M]
    q_cvar = q_sorted[..., :cvar_k].mean(dim=-1)  # [B, M]
    val_m = mean_weight * q_mean + (1.0 - mean_weight) * q_cvar  # [B, M]
    if val_m.shape[1] > 1:
        std_m = val_m.std(dim=-1, unbiased=False)
        return val_m.mean(dim=-1) - 0.5 * std_m
    return val_m.squeeze(-1)


class GPURingReplayBuffer:
    """Replay buffer circular en GPU VRAM indexado por timestamp (ahorra 24x de memoria)."""

    def __init__(self, capacity: int, port_dim: int, act_dim: int, device: torch.device | str) -> None:
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.curr_t = torch.empty(self.capacity, device=self.device, dtype=torch.int32)
        self.curr_port = torch.empty((self.capacity, port_dim), device=self.device, dtype=torch.float32)
        self.action = torch.empty((self.capacity, act_dim), device=self.device, dtype=torch.float32)
        self.reward = torch.empty(self.capacity, device=self.device, dtype=torch.float32)
        self.next_t = torch.empty(self.capacity, device=self.device, dtype=torch.int32)
        self.next_port = torch.empty((self.capacity, port_dim), device=self.device, dtype=torch.float32)
        self.done = torch.empty(self.capacity, device=self.device, dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(
        self,
        curr_t: torch.Tensor,
        curr_port: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_t: torch.Tensor,
        next_port: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        n = curr_t.shape[0]
        if n >= self.capacity:
            curr_t = curr_t[-self.capacity :]
            curr_port = curr_port[-self.capacity :]
            action = action[-self.capacity :]
            reward = reward[-self.capacity :]
            next_t = next_t[-self.capacity :]
            next_port = next_port[-self.capacity :]
            done = done[-self.capacity :]
            n = self.capacity

        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.curr_t[sl] = curr_t.to(torch.int32)
            self.curr_port[sl] = curr_port
            self.action[sl] = action
            self.reward[sl] = reward
            self.next_t[sl] = next_t.to(torch.int32)
            self.next_port[sl] = next_port
            self.done[sl] = done
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.curr_t[self.ptr :] = curr_t[:first].to(torch.int32)
            self.curr_port[self.ptr :] = curr_port[:first]
            self.action[self.ptr :] = action[:first]
            self.reward[self.ptr :] = reward[:first]
            self.next_t[self.ptr :] = next_t[:first].to(torch.int32)
            self.next_port[self.ptr :] = next_port[:first]
            self.done[self.ptr :] = done[:first]

            self.curr_t[:rem] = curr_t[first:].to(torch.int32)
            self.curr_port[:rem] = curr_port[first:]
            self.action[:rem] = action[first:]
            self.reward[:rem] = reward[first:]
            self.next_t[:rem] = next_t[first:].to(torch.int32)
            self.next_port[:rem] = next_port[first:]
            self.done[:rem] = done[first:]

        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        features: torch.Tensor,
        offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        ct = self.curr_t[idx].long()
        nt = self.next_t[idx].long()
        c_win = features[ct.unsqueeze(-1) - offsets.unsqueeze(0)]
        n_win = features[nt.unsqueeze(-1) - offsets.unsqueeze(0)]
        return (
            c_win,
            self.curr_port[idx],
            self.action[idx],
            self.reward[idx],
            n_win,
            self.next_port[idx],
            self.done[idx],
        )

    @torch.no_grad()
    def sample_with_t(
        self,
        batch_size: int,
        features: torch.Tensor,
        offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        ct = self.curr_t[idx].long()
        nt = self.next_t[idx].long()
        c_win = features[ct.unsqueeze(-1) - offsets.unsqueeze(0)]
        n_win = features[nt.unsqueeze(-1) - offsets.unsqueeze(0)]
        return (
            ct,
            c_win,
            self.curr_port[idx],
            self.action[idx],
            self.reward[idx],
            n_win,
            self.next_port[idx],
            self.done[idx],
        )
