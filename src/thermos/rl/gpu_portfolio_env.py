"""Entorno de portafolio multi-activo vectorizado 100% residente en GPU VRAM."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class DeterministicEvalResult:
    equity_curve: np.ndarray
    bar_returns: np.ndarray
    weights_history: np.ndarray
    total_return: float
    sharpe_annualized: float
    max_drawdown_pct: float
    calmar_ratio: float
    avg_turnover_one_way: float
    total_trades_rebalances: int


class GPUPortfolioEnv:
    """Simulador vectorial multi-activo sin sincronización CPU-GPU durante el rollout."""

    def __init__(
        self,
        features: torch.Tensor,
        exec_ret: torch.Tensor,
        exec_fund: torch.Tensor,
        num_envs: int = 512,
        lookback: int = 24,
        c_rt: float = 0.0020,
        deadband: float = 0.03,
        train_mode: bool = True,
        min_ep_len: int = 360,
        max_ep_len: int = 1080,
        feat_noise_std: float = 0.03,
        feat_dropout_p: float = 0.05,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.features = features.to(device=self.device, dtype=torch.float32)
        self.exec_ret = exec_ret.to(device=self.device, dtype=torch.float32)
        self.exec_fund = exec_fund.to(device=self.device, dtype=torch.float32)

        self.T, self.N, self.F = self.features.shape
        self.B = int(num_envs)
        self.L = int(lookback)
        self.c_rt_default = float(c_rt)
        self.deadband = float(deadband)
        self.train_mode = bool(train_mode)
        self.feat_noise_std = float(feat_noise_std)
        self.feat_dropout_p = float(feat_dropout_p)

        if self.T <= self.L + 4:
            raise ValueError(f"Serie demasiado corta ({self.T}) para lookback={self.L}")

        self.min_start = self.L - 1
        self.max_end = self.T - 1
        avail_len = max(self.max_end - self.min_start, 2)
        self.min_ep_len = min(int(min_ep_len), max(avail_len // 2, 2))
        self.max_ep_len = min(int(max_ep_len), avail_len)
        if self.max_ep_len < self.min_ep_len:
            self.max_ep_len = self.min_ep_len

        self._offsets = torch.arange(self.L - 1, -1, -1, device=self.device, dtype=torch.long)

        # Precomputar vol_regime [T] y pesos de sobremuestreo bear/alta volatilidad
        btc_ret = self.exec_ret[:, 0]
        abs_ret = btc_ret.abs()
        kernel = torch.ones((1, 1, 18), device=self.device, dtype=torch.float32) / 18.0
        padded_abs = torch.nn.functional.pad(abs_ret.view(1, 1, -1), (17, 0), mode="replicate")
        rvol_proxy = torch.nn.functional.conv1d(padded_abs, kernel).view(-1) * math.sqrt(2190.0)
        self.vol_regime = torch.clamp(rvol_proxy, 0.0, 3.0)

        # Probabilidades de inicio para domain randomization (50% uniforme, 50% bear/vol)
        valid_len = max(self.max_end - self.min_start - 1, 1)
        self._uniform_probs = torch.ones(valid_len, device=self.device, dtype=torch.float32) / valid_len

        # Detectar tramos bajistas o de alta volatilidad usando retornos pasados causales (18b)
        padded_ret = torch.nn.functional.pad(btc_ret.view(1, 1, -1), (17, 0), mode="constant", value=0.0)
        sum_ret_18 = torch.nn.functional.conv1d(padded_ret, torch.ones((1, 1, 18), device=self.device)).view(-1)
        valid_vol = self.vol_regime[self.min_start : self.min_start + valid_len]
        valid_ret = sum_ret_18[self.min_start : self.min_start + valid_len]
        is_hard = (valid_vol > torch.median(valid_vol)) | (valid_ret < 0.0)
        hard_weights = torch.where(is_hard, 3.0, 0.5)
        self._hard_probs = hard_weights / hard_weights.sum()

        # Estado residente en VRAM
        self.t_idx = torch.zeros(self.B, device=self.device, dtype=torch.long)
        self.ep_end = torch.zeros(self.B, device=self.device, dtype=torch.long)
        self.w_prev = torch.zeros((self.B, self.N + 1), device=self.device, dtype=torch.float32)
        self.equity = torch.ones(self.B, device=self.device, dtype=torch.float32)
        self.peak_equity = torch.ones(self.B, device=self.device, dtype=torch.float32)
        self.current_dd = torch.zeros(self.B, device=self.device, dtype=torch.float32)
        self.turnover_ema = torch.zeros(self.B, device=self.device, dtype=torch.float32)
        self.c_rt_ep = torch.full((self.B,), self.c_rt_default, device=self.device, dtype=torch.float32)

        self.reset_all()

    def _sample_reset_state(self, mask: torch.Tensor) -> None:
        n_reset = int(mask.sum().item()) if not self.train_mode else self.B
        # Branchless: siempre samplea tamaño B y selecciona con torch.where para cero branching
        if self.train_mode:
            use_hard = torch.rand(self.B, device=self.device) < 0.5
            valid_len = len(self._uniform_probs)
            u_idx = torch.randint(0, valid_len, (self.B,), device=self.device)
            h_idx = torch.multinomial(self._hard_probs, self.B, replacement=True)
            rel_start = torch.where(use_hard, h_idx, u_idx)
            new_t = self.min_start + rel_start
            ep_len = torch.randint(self.min_ep_len, self.max_ep_len + 1, (self.B,), device=self.device)
            new_end = torch.clamp(new_t + ep_len, max=self.max_end)
            # Asegurar al menos 1 paso válido
            new_t = torch.minimum(new_t, torch.clamp(new_end - 1, min=self.min_start))
            new_c_rt = torch.empty(self.B, device=self.device).uniform_(0.0015, 0.0035)

            # 50% 100% cash, 50% Dirichlet aleatorio
            exp_noise = -torch.log(torch.clamp(torch.rand((self.B, self.N + 1), device=self.device), min=1e-6))
            dir_w = exp_noise / exp_noise.sum(dim=-1, keepdim=True)
            cash_w = torch.zeros((self.B, self.N + 1), device=self.device)
            cash_w[:, 0] = 1.0
            use_cash = (torch.rand(self.B, device=self.device) < 0.5).unsqueeze(-1)
            new_w = torch.where(use_cash, cash_w, dir_w)
        else:
            del n_reset
            new_t = torch.full((self.B,), self.min_start, device=self.device, dtype=torch.long)
            new_end = torch.full((self.B,), self.max_end, device=self.device, dtype=torch.long)
            new_c_rt = torch.full((self.B,), self.c_rt_default, device=self.device, dtype=torch.float32)
            new_w = torch.zeros((self.B, self.N + 1), device=self.device, dtype=torch.float32)
            new_w[:, 0] = 1.0

        self.t_idx = torch.where(mask, new_t, self.t_idx)
        self.ep_end = torch.where(mask, new_end, self.ep_end)
        self.c_rt_ep = torch.where(mask, new_c_rt, self.c_rt_ep)
        self.w_prev = torch.where(mask.unsqueeze(-1), new_w, self.w_prev)
        self.equity = torch.where(mask, torch.ones_like(self.equity), self.equity)
        self.peak_equity = torch.where(mask, torch.ones_like(self.peak_equity), self.peak_equity)
        self.current_dd = torch.where(mask, torch.zeros_like(self.current_dd), self.current_dd)
        self.turnover_ema = torch.where(mask, torch.zeros_like(self.turnover_ema), self.turnover_ema)

    def reset_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        mask = torch.ones(self.B, device=self.device, dtype=torch.bool)
        self._sample_reset_state(mask)
        return self.get_market_windows(self.t_idx, augment=self.train_mode), self.get_port_state()

    def get_market_windows(self, t_indices: torch.Tensor, augment: bool = False) -> torch.Tensor:
        idx = t_indices.unsqueeze(-1) - self._offsets.unsqueeze(0)  # [B, L]
        win = self.features[idx]  # [B, L, N, F]
        if augment:
            if self.feat_noise_std > 0.0:
                win = win + torch.randn_like(win) * self.feat_noise_std
            if self.feat_dropout_p > 0.0:
                keep_prob = 1.0 - self.feat_dropout_p
                drop_mask = (torch.rand((win.shape[0], 1, 1, win.shape[-1]), device=self.device) < keep_prob).to(
                    win.dtype
                )
                win = win * (drop_mask / keep_prob)
        return win

    def get_port_state(self) -> torch.Tensor:
        log_eq = torch.log(torch.clamp(self.equity, min=1e-4))
        vol = self.vol_regime[self.t_idx]
        return torch.cat(
            [
                self.w_prev,
                self.current_dd.unsqueeze(-1),
                log_eq.unsqueeze(-1),
                self.turnover_ema.unsqueeze(-1),
                vol.unsqueeze(-1),
            ],
            dim=-1,
        )

    @torch.no_grad()
    def step(
        self, w_target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Avanza un paso en todos los entornos en paralelo con contabilidad exacta en float32."""
        w_t = w_target.to(device=self.device, dtype=torch.float32)
        w_t = torch.clamp(w_t, min=0.0)
        w_t = w_t / torch.clamp(w_t.sum(dim=-1, keepdim=True), min=1e-8)

        # Deadband de turnover: 0.5 * sum(|w_target - w_prev|) < deadband -> mantener w_prev
        turnover_one_way_raw = 0.5 * torch.abs(w_t - self.w_prev).sum(dim=-1)
        apply_rebal = (turnover_one_way_raw >= self.deadband).unsqueeze(-1)
        w_exec = torch.where(apply_rebal, w_t, self.w_prev)

        # Costo exacto de ejecución sobre delta de activos de riesgo (10 bps por lado para c_rt=20 bps)
        risky_delta = torch.abs(w_exec[:, 1:] - self.w_prev[:, 1:]).sum(dim=-1)
        one_way_cost = 0.5 * self.c_rt_ep
        fee = one_way_cost * risky_delta

        # Retornos y funding en la barra siguiente t+1 (exec_ret[t_idx], exec_fund[t_idx])
        r_bar = self.exec_ret[self.t_idx]  # [B, N]
        f_bar = self.exec_fund[self.t_idx]  # [B, N]
        net_asset_ret = r_bar - f_bar
        port_gross = (w_exec[:, 1:] * net_asset_ret).sum(dim=-1)
        port_net = torch.clamp(port_gross - fee, min=-0.95)
        log_ret = torch.log1p(port_net)

        # Actualizar equity, drawdown y pesos tras deriva natural
        new_equity = self.equity * (1.0 + port_net)
        new_peak = torch.maximum(self.peak_equity, new_equity)
        new_dd = torch.clamp(1.0 - new_equity / torch.clamp(new_peak, min=1e-6), min=0.0)
        delta_dd_pos = torch.clamp(new_dd - self.current_dd, min=0.0)

        risky_sq_diff = ((w_exec[:, 1:] - self.w_prev[:, 1:]) ** 2).sum(dim=-1)
        reward = 100.0 * (
            log_ret
            - 1.5 * (torch.clamp(-port_net, min=0.0) ** 2)
            - 0.5 * delta_dd_pos
            - 0.002 * risky_sq_diff
        )

        # Deriva natural de pesos
        v_risky = w_exec[:, 1:] * torch.clamp(1.0 + net_asset_ret, min=1e-4)
        v_all = torch.cat([w_exec[:, :1], v_risky], dim=-1)
        w_drifted = v_all / torch.clamp(v_all.sum(dim=-1, keepdim=True), min=1e-8)

        actual_turnover = 0.5 * torch.abs(w_exec - self.w_prev).sum(dim=-1)
        new_turnover_ema = 0.90 * self.turnover_ema + 0.10 * actual_turnover

        # Avanzar estado temporal para guardar transición next_state real antes del reset
        curr_t = self.t_idx.clone()
        curr_port = self.get_port_state()
        next_t_trans = torch.clamp(self.t_idx + 1, max=self.T - 1)

        self.t_idx = next_t_trans
        self.w_prev = w_drifted
        self.equity = new_equity
        self.peak_equity = new_peak
        self.current_dd = new_dd
        self.turnover_ema = new_turnover_ema

        next_port_trans = self.get_port_state()

        # Terminación real (solo quiebra <10% equity) vs truncación por fin de sub-episodio
        terminated = new_equity < 0.10
        truncated = (next_t_trans >= self.ep_end) | (next_t_trans >= self.max_end)
        done_reset = terminated | truncated

        # Auto-reset branchless para los entornos terminados/truncados
        self._sample_reset_state(done_reset)
        next_obs_win = self.get_market_windows(self.t_idx, augment=self.train_mode)
        next_obs_port = self.get_port_state()

        info = {
            "curr_t_idx": curr_t,
            "curr_port_state": curr_port,
            "next_t_idx_trans": next_t_trans,
            "next_port_state_trans": next_port_trans,
            "terminated": terminated.to(torch.float32),
            "truncated": truncated.to(torch.float32),
            "port_net": port_net,
        }
        return next_obs_win, next_obs_port, reward, done_reset, info


@torch.no_grad()
def run_deterministic_eval(
    actor_fn,
    features: torch.Tensor,
    exec_ret: torch.Tensor,
    exec_fund: torch.Tensor,
    start_idx: int,
    end_idx: int,
    c_rt: float = 0.0020,
    lag_bars: int = 0,
    deadband: float = 0.03,
    lookback: int = 24,
    initial_equity: float = 50.0,
) -> DeterministicEvalResult:
    """Evalúa determinísticamente una política (o ensamble) sobre [start_idx, end_idx)."""
    device = features.device
    n_assets = features.shape[1]
    eff_start = max(int(start_idx), lookback - 1 + lag_bars)
    eff_end = min(int(end_idx), features.shape[0] - 1)
    if eff_end <= eff_start:
        raise ValueError(f"Ventana de evaluación inválida: [{eff_start}, {eff_end})")

    offsets = torch.arange(lookback - 1, -1, -1, device=device, dtype=torch.long)

    # Precomputar vol_regime causal igual que GPUPortfolioEnv
    btc_ret = exec_ret[:, 0]
    padded_abs = torch.nn.functional.pad(btc_ret.abs().view(1, 1, -1), (17, 0), mode="replicate")
    kernel = torch.ones((1, 1, 18), device=device, dtype=torch.float32) / 18.0
    vol_regime = torch.clamp(
        torch.nn.functional.conv1d(padded_abs, kernel).view(-1) * math.sqrt(2190.0), 0.0, 3.0
    )

    w_prev = torch.zeros((1, n_assets + 1), device=device, dtype=torch.float32)
    w_prev[0, 0] = 1.0
    equity = 1.0
    peak_equity = 1.0
    current_dd = 0.0
    turnover_ema = 0.0

    equities: list[float] = [initial_equity]
    bar_rets: list[float] = []
    weights_hist: list[np.ndarray] = []
    turnovers: list[float] = []
    rebalance_count = 0
    one_way_cost = 0.5 * float(c_rt)

    for t in range(eff_start, eff_end):
        obs_t = t - lag_bars
        idx = torch.tensor([obs_t], device=device, dtype=torch.long).unsqueeze(-1) - offsets.unsqueeze(0)
        win = features[idx]  # [1, L, N, F]
        port_state = torch.cat(
            [
                w_prev,
                torch.tensor([[current_dd, math.log(max(equity, 1e-4)), turnover_ema, float(vol_regime[obs_t])]],
                             device=device, dtype=torch.float32),
            ],
            dim=-1,
        )

        w_target = actor_fn(win, port_state)
        w_target = torch.clamp(w_target, min=0.0)
        w_target = w_target / torch.clamp(w_target.sum(dim=-1, keepdim=True), min=1e-8)

        turnover_raw = float((0.5 * torch.abs(w_target - w_prev).sum(dim=-1)).item())
        if turnover_raw >= deadband:
            w_exec = w_target
            rebalance_count += 1
        else:
            w_exec = w_prev

        risky_delta = float(torch.abs(w_exec[:, 1:] - w_prev[:, 1:]).sum(dim=-1).item())
        fee = one_way_cost * risky_delta

        r_bar = exec_ret[t]
        f_bar = exec_fund[t]
        net_asset_ret = r_bar - f_bar
        port_gross = float((w_exec[0, 1:] * net_asset_ret).sum().item())
        port_net = max(port_gross - fee, -0.95)

        equity *= 1.0 + port_net
        peak_equity = max(peak_equity, equity)
        current_dd = max(0.0, 1.0 - equity / max(peak_equity, 1e-6))

        actual_turnover = float((0.5 * torch.abs(w_exec - w_prev).sum(dim=-1)).item())
        turnover_ema = 0.90 * turnover_ema + 0.10 * actual_turnover

        v_risky = w_exec[:, 1:] * torch.clamp(1.0 + net_asset_ret.unsqueeze(0), min=1e-4)
        v_all = torch.cat([w_exec[:, :1], v_risky], dim=-1)
        w_prev = v_all / torch.clamp(v_all.sum(dim=-1, keepdim=True), min=1e-8)

        equities.append(equity * initial_equity)
        bar_rets.append(port_net)
        weights_hist.append(w_exec[0].detach().cpu().numpy())
        turnovers.append(actual_turnover)

    eq_arr = np.asarray(equities, dtype=np.float64)
    ret_arr = np.asarray(bar_rets, dtype=np.float64)
    total_ret = float(eq_arr[-1] / eq_arr[0] - 1.0)

    std = float(np.std(ret_arr, ddof=1)) if len(ret_arr) > 1 else 0.0
    sharpe = float((np.mean(ret_arr) / std) * math.sqrt(2190.0)) if std > 1e-12 else 0.0

    peaks = np.maximum.accumulate(eq_arr)
    dds = 1.0 - eq_arr / np.maximum(peaks, 1e-12)
    max_dd = float(np.max(dds)) if len(dds) > 0 else 0.0

    years = max(len(ret_arr) / 2190.0, 1e-6)
    cagr = (eq_arr[-1] / eq_arr[0]) ** (1.0 / years) - 1.0 if eq_arr[-1] > 0 else -1.0
    calmar = float(cagr / max_dd) if max_dd > 1e-6 else 0.0

    return DeterministicEvalResult(
        equity_curve=eq_arr,
        bar_returns=ret_arr,
        weights_history=np.asarray(weights_hist, dtype=np.float32),
        total_return=total_ret,
        sharpe_annualized=sharpe,
        max_drawdown_pct=max_dd,
        calmar_ratio=calmar,
        avg_turnover_one_way=float(np.mean(turnovers)) if turnovers else 0.0,
        total_trades_rebalances=rebalance_count,
    )
