"""Entorno vectorial GPU v2: Long/Short/Cash con apalancamiento flexible y contabilidad exacta de futuros."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class DeterministicEvalV2Result:
    equity_curve: np.ndarray
    bar_returns: np.ndarray
    weights_history: np.ndarray
    total_return: float
    total_return_pct: float
    sharpe_annualized: float
    max_drawdown_pct: float
    calmar_ratio: float
    total_rebalances: int
    avg_gross_leverage: float
    avg_net_exposure: float
    pct_bars_cash: float
    pct_bars_long: float
    pct_bars_short: float
    long_pnl_contrib: float
    short_pnl_contrib: float


def clip_signed_weights(
    w: torch.Tensor, max_leverage: float = 3.0, max_asset_weight: float = 2.0
) -> torch.Tensor:
    """Acota cada activo a [-max_asset_weight, +max_asset_weight] y el bruto a <= max_leverage."""
    w_c = torch.clamp(w, min=-max_asset_weight, max=max_asset_weight)
    gross = torch.abs(w_c).sum(dim=-1, keepdim=True)
    scale = torch.clamp(max_leverage / torch.clamp(gross, min=1e-8), max=1.0)
    return w_c * scale


class GPUPortfolioEnvV2:
    """Entorno Multi-Activo Long/Short/Cash residente en VRAM con apalancamiento flexible."""

    def __init__(
        self,
        features: torch.Tensor,
        exec_ret: torch.Tensor,
        exec_fund: torch.Tensor,
        num_envs: int = 1024,
        lookback: int = 24,
        decision_stride: int = 6,
        c_rt: float = 0.0020,
        deadband: float = 0.15,
        max_leverage: float = 3.0,
        max_asset_weight: float = 2.0,
        train_mode: bool = True,
        min_ep_len: int = 360,
        max_ep_len: int = 1080,
        feat_noise_std: float = 0.05,
        feat_dropout_p: float = 0.10,
        hard_sample_prob: float = 0.0,
        btc_regime_shield: bool = False,
        btc_sma_pair: torch.Tensor | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.features = features.to(device=self.device, dtype=torch.float32)
        self.exec_ret = exec_ret.to(device=self.device, dtype=torch.float32)
        self.exec_fund = exec_fund.to(device=self.device, dtype=torch.float32)

        self.T, self.N, self.F = self.features.shape
        self.B = int(num_envs)
        self.L = int(lookback)
        self.decision_stride = max(1, int(decision_stride))
        self.port_dim = self.N + 5  # [w_1..w_N, gross_lev, net_exp, current_dd, log_eq, vol_regime]
        self.c_rt_default = float(c_rt)
        self.train_mode = bool(train_mode)
        self.deadband = 0.0 if self.train_mode else float(deadband)
        self.max_leverage = float(max_leverage)
        self.max_asset_weight = float(max_asset_weight)
        self.feat_noise_std = float(feat_noise_std)
        self.feat_dropout_p = float(feat_dropout_p)
        self.hard_sample_prob = float(hard_sample_prob)
        self.btc_regime_shield = bool(btc_regime_shield)
        self.btc_sma_pair = (
            btc_sma_pair.to(device=self.device, dtype=torch.float32) if btc_sma_pair is not None else None
        )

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

        # Régimen causal de volatilidad BTC y probabilidades de sobremuestreo bear/alta vol
        btc_ret = self.exec_ret[:, 0]
        padded_abs = torch.nn.functional.pad(btc_ret.abs().view(1, 1, -1), (17, 0), mode="replicate")
        kernel = torch.ones((1, 1, 18), device=self.device, dtype=torch.float32) / 18.0
        self.vol_regime = torch.clamp(
            torch.nn.functional.conv1d(padded_abs, kernel).view(-1) * math.sqrt(2190.0), 0.0, 3.0
        )

        valid_len = max(self.max_end - self.min_start - 1, 1)
        self._uniform_probs = torch.ones(valid_len, device=self.device, dtype=torch.float32) / valid_len

        padded_ret = torch.nn.functional.pad(btc_ret.view(1, 1, -1), (17, 0), mode="constant", value=0.0)
        sum_ret_18 = torch.nn.functional.conv1d(padded_ret, torch.ones((1, 1, 18), device=self.device)).view(-1)
        valid_vol = self.vol_regime[self.min_start : self.min_start + valid_len]
        valid_ret = sum_ret_18[self.min_start : self.min_start + valid_len]
        is_hard = (valid_vol > torch.median(valid_vol)) | (valid_ret < 0.0)
        hard_weights = torch.where(is_hard, 3.0, 0.5)
        self._hard_probs = hard_weights / hard_weights.sum()

        self.t_idx = torch.zeros(self.B, device=self.device, dtype=torch.long)
        self.ep_end = torch.zeros(self.B, device=self.device, dtype=torch.long)
        self.w_prev = torch.zeros((self.B, self.N), device=self.device, dtype=torch.float32)
        self.equity = torch.ones(self.B, device=self.device, dtype=torch.float32)
        self.peak_equity = torch.ones(self.B, device=self.device, dtype=torch.float32)
        self.current_dd = torch.zeros(self.B, device=self.device, dtype=torch.float32)
        self.c_rt_ep = torch.full((self.B,), self.c_rt_default, device=self.device, dtype=torch.float32)

        self.reset_all()

    def _sample_reset_state(self, mask: torch.Tensor) -> None:
        if self.train_mode:
            use_hard = torch.rand(self.B, device=self.device) < self.hard_sample_prob
            valid_len = len(self._uniform_probs)
            u_idx = torch.randint(0, valid_len, (self.B,), device=self.device)
            h_idx = torch.multinomial(self._hard_probs, self.B, replacement=True)
            rel_start = torch.where(use_hard, h_idx, u_idx)
            new_t = self.min_start + rel_start
            ep_len = torch.randint(self.min_ep_len, self.max_ep_len + 1, (self.B,), device=self.device)
            new_end = torch.clamp(new_t + ep_len, max=self.max_end)
            new_t = torch.minimum(new_t, torch.clamp(new_end - 1, min=self.min_start))
            new_c_rt = torch.empty(self.B, device=self.device).uniform_(0.0015, 0.0030)

            # 50% flat (100% cash), 50% posiciones iniciales Long/Short aleatorias
            rand_w = torch.empty((self.B, self.N), device=self.device).uniform_(-0.7, 0.7)
            rand_w = clip_signed_weights(rand_w, self.max_leverage, self.max_asset_weight)
            flat_w = torch.zeros((self.B, self.N), device=self.device)
            use_flat = (torch.rand(self.B, device=self.device) < 0.5).unsqueeze(-1)
            new_w = torch.where(use_flat, flat_w, rand_w)
        else:
            new_t = torch.full((self.B,), self.min_start, device=self.device, dtype=torch.long)
            new_end = torch.full((self.B,), self.max_end, device=self.device, dtype=torch.long)
            new_c_rt = torch.full((self.B,), self.c_rt_default, device=self.device, dtype=torch.float32)
            new_w = torch.zeros((self.B, self.N), device=self.device, dtype=torch.float32)

        self.t_idx = torch.where(mask, new_t, self.t_idx)
        self.ep_end = torch.where(mask, new_end, self.ep_end)
        self.c_rt_ep = torch.where(mask, new_c_rt, self.c_rt_ep)
        self.w_prev = torch.where(mask.unsqueeze(-1), new_w, self.w_prev)
        self.equity = torch.where(mask, torch.ones_like(self.equity), self.equity)
        self.peak_equity = torch.where(mask, torch.ones_like(self.peak_equity), self.peak_equity)
        self.current_dd = torch.where(mask, torch.zeros_like(self.current_dd), self.current_dd)

    def reset_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        mask = torch.ones(self.B, device=self.device, dtype=torch.bool)
        self._sample_reset_state(mask)
        return self.get_market_windows(self.t_idx, augment=self.train_mode), self.get_port_state()

    def get_market_windows(self, t_indices: torch.Tensor, augment: bool = False) -> torch.Tensor:
        idx = t_indices.unsqueeze(-1) - self._offsets.unsqueeze(0)
        win = self.features[idx]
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
        gross_lev = torch.abs(self.w_prev).sum(dim=-1, keepdim=True)
        net_exp = self.w_prev.sum(dim=-1, keepdim=True)
        log_eq = torch.log(torch.clamp(self.equity, min=1e-4)).unsqueeze(-1)
        vol = self.vol_regime[self.t_idx].unsqueeze(-1)
        return torch.cat(
            [
                self.w_prev,
                gross_lev,
                net_exp,
                self.current_dd.unsqueeze(-1),
                log_eq,
                vol,
            ],
            dim=-1,
        )

    @torch.no_grad()
    def step(
        self, w_target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        w_t = clip_signed_weights(
            w_target.to(device=self.device, dtype=torch.float32),
            max_leverage=self.max_leverage,
            max_asset_weight=self.max_asset_weight,
        )
        if self.btc_regime_shield and self.btc_sma_pair is not None:
            sma_now = self.btc_sma_pair[self.t_idx]  # [B, 2] -> [b120, b300]
            bear = ((sma_now[:, 0] < 0.0) & (sma_now[:, 1] < 0.0)).unsqueeze(-1)
            bull = ((sma_now[:, 0] > 0.0) & (sma_now[:, 1] > 0.0)).unsqueeze(-1)
            w_t = torch.where(bear, torch.clamp(w_t, max=0.0), w_t)
            w_t = torch.where(bull, torch.clamp(w_t, min=0.0), w_t)

        # Histéresis alta: si sum(|w_target - w_prev|) < deadband, no rebalancear
        traded_l1_raw = torch.abs(w_t - self.w_prev).sum(dim=-1)
        apply_rebal = (traded_l1_raw >= self.deadband).unsqueeze(-1)
        w_curr = torch.where(apply_rebal, w_t, self.w_prev)

        traded_l1 = torch.abs(w_curr - self.w_prev).sum(dim=-1)
        fee = (0.5 * self.c_rt_ep) * traded_l1

        eq_curr = self.equity.clone()
        terminated = torch.zeros(self.B, device=self.device, dtype=torch.bool)
        for k in range(self.decision_stride):
            bar_t = torch.clamp(self.t_idx + k, max=self.T - 1)
            if k == 0:
                active_bar = ~terminated
            else:
                active_bar = ((self.t_idx + k) < self.ep_end) & ((self.t_idx + k) < self.max_end) & (~terminated)

            r_bar = self.exec_ret[bar_t]
            f_bar = self.exec_fund[bar_t]
            net_asset_ret = r_bar - f_bar
            bar_gross = (w_curr * net_asset_ret).sum(dim=-1)
            bar_net = torch.clamp(bar_gross - (fee if k == 0 else 0.0), min=-0.95)

            bar_mult = torch.where(active_bar, 1.0 + bar_net, torch.ones_like(bar_net))
            eq_curr = eq_curr * bar_mult
            terminated = terminated | (eq_curr <= 0.15)

            w_step_drift = (
                w_curr
                * torch.clamp(1.0 + net_asset_ret, min=0.05)
                / torch.clamp(1.0 + bar_net, min=0.10).unsqueeze(-1)
            )
            w_step_drift = torch.clamp(w_step_drift, min=-self.max_leverage * 1.2, max=self.max_leverage * 1.2)
            w_curr = torch.where(active_bar.unsqueeze(-1), w_step_drift, w_curr)

        port_net = torch.clamp(eq_curr / torch.clamp(self.equity, min=1e-6) - 1.0, min=-0.95)
        new_equity = eq_curr
        new_peak = torch.maximum(self.peak_equity, new_equity)
        new_dd = torch.clamp(1.0 - new_equity / torch.clamp(new_peak, min=1e-6), min=0.0)
        log_ret = torch.log1p(port_net)
        reward = 100.0 * (log_ret - 0.5 * (port_net ** 2)) - torch.where(terminated, 20.0, 0.0)

        curr_t = self.t_idx.clone()
        curr_port = self.get_port_state()
        next_t_trans = torch.clamp(self.t_idx + self.decision_stride, max=self.T - 1)

        self.t_idx = next_t_trans
        self.w_prev = w_curr
        self.equity = new_equity
        self.peak_equity = new_peak
        self.current_dd = new_dd

        next_port_trans = self.get_port_state()
        truncated = (next_t_trans >= self.ep_end) | (next_t_trans >= self.max_end)
        done_reset = terminated | truncated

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
def run_deterministic_eval_v2(
    actor_fn,
    features: torch.Tensor,
    exec_ret: torch.Tensor,
    exec_fund: torch.Tensor,
    start_idx: int,
    end_idx: int,
    c_rt: float = 0.0020,
    lag_bars: int = 0,
    deadband: float = 0.15,
    decision_stride: int = 6,
    max_leverage: float = 3.0,
    max_asset_weight: float = 2.0,
    min_notional_weight: float = 0.0,
    lookback: int = 24,
    initial_equity: float = 50.0,
) -> DeterministicEvalV2Result:
    """Evalúa determinísticamente pesos firmados Long/Short/Cash en [start_idx, end_idx)."""
    device = features.device
    n_assets = features.shape[1]
    eff_start = max(int(start_idx), lookback - 1 + lag_bars)
    eff_end = min(int(end_idx), features.shape[0] - 1)
    if eff_end <= eff_start:
        raise ValueError(f"Ventana de evaluación v2 inválida: [{eff_start}, {eff_end})")

    offsets = torch.arange(lookback - 1, -1, -1, device=device, dtype=torch.long)

    btc_ret = exec_ret[:, 0]
    padded_abs = torch.nn.functional.pad(btc_ret.abs().view(1, 1, -1), (17, 0), mode="replicate")
    kernel = torch.ones((1, 1, 18), device=device, dtype=torch.float32) / 18.0
    vol_regime = torch.clamp(
        torch.nn.functional.conv1d(padded_abs, kernel).view(-1) * math.sqrt(2190.0), 0.0, 3.0
    )

    w_prev = torch.zeros((1, n_assets), device=device, dtype=torch.float32)
    equity = 1.0
    peak_equity = 1.0
    current_dd = 0.0

    equities: list[float] = [initial_equity]
    bar_rets: list[float] = []
    weights_hist: list[np.ndarray] = []
    rebalance_count = 0
    one_way_cost = 0.5 * float(c_rt)
    long_pnl_contrib = 0.0
    short_pnl_contrib = 0.0

    stride = max(1, int(decision_stride))
    for t in range(eff_start, eff_end):
        if (t - eff_start) % stride == 0:
            obs_t = t - lag_bars
            idx = torch.tensor([obs_t], device=device, dtype=torch.long).unsqueeze(-1) - offsets.unsqueeze(0)
            win = features[idx]
            gross_lev = float(torch.abs(w_prev).sum().item())
            net_exp = float(w_prev.sum().item())
            port_state = torch.cat(
                [
                    w_prev,
                    torch.tensor(
                        [[gross_lev, net_exp, current_dd, math.log(max(equity, 1e-4)), float(vol_regime[obs_t])]],
                        device=device,
                        dtype=torch.float32,
                    ),
                ],
                dim=-1,
            )

            w_target = clip_signed_weights(actor_fn(win, port_state).float(), max_leverage, max_asset_weight)
            if min_notional_weight > 0.0:
                eq_usd = max(equity * initial_equity, 1.0)
                eff_min_w = max(min_notional_weight, 10.50 / eq_usd) if min_notional_weight >= 0.20 else min_notional_weight
                w_target = torch.where(torch.abs(w_target) >= eff_min_w, w_target, torch.zeros_like(w_target))

            traded_raw = float(torch.abs(w_target - w_prev).sum().item())
            if traded_raw >= deadband:
                w_exec = w_target
                rebalance_count += 1
            else:
                w_exec = w_prev
        else:
            w_exec = w_prev

        traded_l1 = float(torch.abs(w_exec - w_prev).sum().item())
        fee = one_way_cost * traded_l1

        r_bar = exec_ret[t]
        f_bar = exec_fund[t]
        net_asset_ret = r_bar - f_bar
        per_asset_pnl = w_exec[0] * net_asset_ret
        long_pnl_contrib += float(torch.where(w_exec[0] > 0.0, per_asset_pnl, torch.zeros_like(per_asset_pnl)).sum().item())
        short_pnl_contrib += float(torch.where(w_exec[0] < 0.0, per_asset_pnl, torch.zeros_like(per_asset_pnl)).sum().item())

        port_gross = float(per_asset_pnl.sum().item())
        port_net = max(port_gross - fee, -0.95)

        equity = max(equity * (1.0 + port_net), 1e-4)
        peak_equity = max(peak_equity, equity)
        current_dd = max(0.0, 1.0 - equity / max(peak_equity, 1e-6))

        w_drifted = (
            w_exec * torch.clamp(1.0 + net_asset_ret.unsqueeze(0), min=0.05) / max(1.0 + port_net, 0.10)
        )
        w_prev = torch.clamp(w_drifted, min=-max_leverage * 1.2, max=max_leverage * 1.2)

        equities.append(equity * initial_equity)
        bar_rets.append(port_net)
        weights_hist.append(w_exec[0].detach().cpu().numpy())

    eq_arr = np.asarray(equities, dtype=np.float64)
    ret_arr = np.asarray(bar_rets, dtype=np.float64)
    w_arr = np.asarray(weights_hist, dtype=np.float32) if weights_hist else np.zeros((0, n_assets), dtype=np.float32)
    total_ret = float(eq_arr[-1] / eq_arr[0] - 1.0)

    std = float(np.std(ret_arr, ddof=1)) if len(ret_arr) > 1 else 0.0
    sharpe = float((np.mean(ret_arr) / std) * math.sqrt(2190.0)) if std > 1e-12 else 0.0

    peaks = np.maximum.accumulate(eq_arr)
    max_dd = float(np.max(1.0 - eq_arr / np.maximum(peaks, 1e-12)))

    years = max(len(ret_arr) / 2190.0, 1e-6)
    cagr = (eq_arr[-1] / eq_arr[0]) ** (1.0 / years) - 1.0 if eq_arr[-1] > 0 else -1.0
    calmar = float(cagr / max_dd) if max_dd > 1e-6 else 0.0

    if len(w_arr) > 0:
        gross_series = np.abs(w_arr).sum(axis=-1)
        net_series = w_arr.sum(axis=-1)
        avg_gross = float(np.mean(gross_series))
        avg_net = float(np.mean(net_series))
        pct_cash = float(np.mean(gross_series < 0.05) * 100.0)
        pct_long = float(np.mean((gross_series >= 0.05) & (net_series > 0.0)) * 100.0)
        pct_short = float(np.mean((gross_series >= 0.05) & (net_series < 0.0)) * 100.0)
    else:
        avg_gross = avg_net = pct_cash = pct_long = pct_short = 0.0

    return DeterministicEvalV2Result(
        equity_curve=eq_arr,
        bar_returns=ret_arr,
        weights_history=w_arr,
        total_return=total_ret,
        total_return_pct=round(total_ret * 100.0, 2),
        sharpe_annualized=round(sharpe, 4),
        max_drawdown_pct=round(max_dd * 100.0, 2),
        calmar_ratio=round(calmar, 4),
        total_rebalances=rebalance_count,
        avg_gross_leverage=round(avg_gross, 4),
        avg_net_exposure=round(avg_net, 4),
        pct_bars_cash=round(pct_cash, 2),
        pct_bars_long=round(pct_long, 2),
        pct_bars_short=round(pct_short, 2),
        long_pnl_contrib=round(long_pnl_contrib * 100.0, 2),
        short_pnl_contrib=round(short_pnl_contrib * 100.0, 2),
    )
