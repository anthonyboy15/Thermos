"""Entrenador Walk-Forward Purgado v3: Compact Meta-Alpha Cross-Asset QR-SAC + 5-Seed Consensus."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from thermos.rl.gpu_portfolio_env_v2 import GPUPortfolioEnvV2, run_deterministic_eval_v2
from thermos.rl.qrsac_network import (
    GPURingReplayBuffer,
    compute_risk_averse_q,
    quantile_huber_loss,
)
from thermos.rl.qrsac_v2 import compute_certainty_scale
from thermos.rl.qrsac_v3 import (
    META_BASE_FEATURE_NAMES,
    AsymmetricLeverageActor,
    CompactBatchedCriticEnsemble,
    clip_asymmetric_weights,
    make_cash_action,
)
from thermos.rl.train_qrsac_v2 import compute_causal_lgbm_priors
from thermos.rl.train_qrsac_walkforward import (
    FoldSpec,
    _set_seed,
    _summarize_curve,
    _val_composite_score,
    build_walkforward_folds,
    fit_robust_scaler_train_only,
)
from thermos.validation.stats_audit import compute_deflated_sharpe_ratio


def select_meta_features(raw_features: np.ndarray, feature_names: list[str] | np.ndarray) -> np.ndarray:
    """Extrae las 12 señales causales de alto SNR desde panel_4h_v2."""
    names = [str(x) for x in feature_names]
    idx = [names.index(col) for col in META_BASE_FEATURE_NAMES]
    return raw_features[:, :, idx].astype(np.float32)


def train_single_seed_fold_v3(
    fold: FoldSpec,
    seed: int,
    norm_features: np.ndarray,
    exec_ret: np.ndarray,
    exec_fund: np.ndarray,
    scaler_med: np.ndarray,
    scaler_iqr: np.ndarray,
    out_dir: Path,
    device: torch.device,
    total_steps: int = 400_000,
    num_envs: int = 1024,
    decision_stride: int = 6,
    batch_size: int = 512,
    buffer_capacity: int = 300_000,
    updates_per_rollout: int = 8,
    eval_every: int = 50_000,
    warmup_steps: int = 15_360,
    lr: float = 3e-4,
    gamma: float = 0.95,
    tau_polyak: float = 0.005,
    n_quantiles: int = 32,
    n_critics: int = 4,
    deadband: float = 0.08,
    max_long: float = 2.0,
    max_short: float = 0.75,
    max_leverage: float = 2.5,
    min_val_rebalances: int = 10,
) -> Path:
    """Entrena un agente QR-SAC v3 compacto con guarda de actividad en Validación."""
    _set_seed(seed + fold.fold_id * 100)
    n_assets = norm_features.shape[1]
    n_features = norm_features.shape[2]
    lookback = 1

    feat_train = torch.tensor(norm_features[: fold.train_end_idx], device=device, dtype=torch.float32)
    ret_train = torch.tensor(exec_ret[: fold.train_end_idx], device=device, dtype=torch.float32)
    fund_train = torch.tensor(exec_fund[: fold.train_end_idx], device=device, dtype=torch.float32)

    feat_val = torch.tensor(norm_features[: fold.val_end_idx], device=device, dtype=torch.float32)
    ret_val = torch.tensor(exec_ret[: fold.val_end_idx], device=device, dtype=torch.float32)
    fund_val = torch.tensor(exec_fund[: fold.val_end_idx], device=device, dtype=torch.float32)

    env = GPUPortfolioEnvV2(
        features=feat_train,
        exec_ret=ret_train,
        exec_fund=fund_train,
        num_envs=num_envs,
        lookback=lookback,
        decision_stride=decision_stride,
        c_rt=0.0020,
        deadband=deadband,
        max_leverage=max_leverage,
        max_asset_weight=max_long,
        train_mode=True,
        feat_noise_std=0.05,
        feat_dropout_p=0.10,
        device=device,
    )

    actor = AsymmetricLeverageActor(
        n_assets=n_assets,
        n_features=n_features,
        max_long=max_long,
        max_short=max_short,
        max_leverage=max_leverage,
    ).to(device)
    critic = CompactBatchedCriticEnsemble(
        n_assets=n_assets,
        n_features=n_features,
        n_critics=n_critics,
        n_quantiles=n_quantiles,
    ).to(device)

    critic_target = copy.deepcopy(critic).to(device)
    for p in critic_target.parameters():
        p.requires_grad_(False)

    actor_opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-3)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-3)

    target_entropy = -15.0
    log_alpha = torch.tensor(math.log(0.005), device=device, dtype=torch.float32, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)

    taus = (torch.arange(n_quantiles, device=device, dtype=torch.float32) + 0.5) / n_quantiles
    replay = GPURingReplayBuffer(
        capacity=buffer_capacity,
        port_dim=env.port_dim,
        act_dim=actor.crit_act_dim,
        device=device,
    )

    use_amp = device.type == "cuda"
    ckpt_path = out_dir / f"best_fold{fold.fold_id}_seed{seed}.pt"
    progress_path = out_dir / "progress.jsonl"

    obs_win, obs_port = env.reset_all()
    sticky_u = torch.randn((num_envs, actor.act_dim), device=device) * 1.2
    steps_done = 0
    next_eval = eval_every
    best_eligible_score = -1e9
    has_eligible = False

    t0 = time.perf_counter()
    pbar = tqdm(
        total=total_steps,
        desc=f"v3 F{fold.fold_id} ({fold.name}) S{seed}",
        unit="step",
        dynamic_ncols=True,
    )
    last_c_loss = 0.0
    last_a_loss = 0.0

    while steps_done < total_steps:
        actor.eval()
        with torch.no_grad():
            if steps_done < warmup_steps:
                resample_mask = torch.rand((num_envs, 1), device=device) < (1.0 / 3.0)
                half = num_envs // 2
                u_rand = torch.randn((num_envs, actor.act_dim), device=device) * 1.2
                if num_envs >= 2:
                    prior_sig = obs_win[half:, -1, :, -1]  # lgbm_pred_18b normalizado
                    u_long_p = torch.clamp(prior_sig * 1.5, -2.5, 2.5) + torch.randn_like(prior_sig) * 0.4
                    u_short_p = torch.clamp(-prior_sig * 1.5, -2.5, 2.5) + torch.randn_like(prior_sig) * 0.4
                    u_lev_p = torch.randn((num_envs - half, 1), device=device) * 0.7
                    u_cand = torch.cat([u_rand[:half], torch.cat([u_long_p, u_short_p, u_lev_p], dim=-1)], dim=0)
                else:
                    u_cand = u_rand
                sticky_u = torch.where(resample_mask, u_cand, sticky_u)
                u_ls = sticky_u[:, : 2 * n_assets]
                u_lev = sticky_u[:, 2 * n_assets :]
                probs = F.softmax(torch.cat([torch.zeros_like(u_ls[:, :1]), u_ls], dim=-1), dim=-1)
                g = torch.sigmoid(u_lev)
                a_sq = torch.cat([probs, g], dim=-1)
                w_target = actor._map_simplex_to_weights(probs, g)
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    w_target, a_sq, _ = actor(obs_win, obs_port, deterministic=False)

        next_win, next_port, reward, _, info = env.step(w_target)
        replay.add_batch(
            curr_t=info["curr_t_idx"],
            curr_port=info["curr_port_state"],
            action=a_sq.float(),
            reward=reward,
            next_t=info["next_t_idx_trans"],
            next_port=info["next_port_state_trans"],
            done=info["terminated"],
        )

        obs_win, obs_port = next_win, next_port
        steps_done += num_envs
        pbar.update(num_envs)

        if steps_done >= warmup_steps and replay.size >= batch_size:
            actor.train()
            critic.train()
            for _ in range(updates_per_rollout):
                b_cwin, b_cport, b_act, b_rew, b_nwin, b_nport, b_done = replay.sample(
                    batch_size, env.features, env._offsets
                )

                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        _, next_asq, next_logp = actor(b_nwin, b_nport, deterministic=False)
                        next_q_all = critic_target(b_nwin, b_nport, next_asq)
                    q_sorted, _ = torch.sort(next_q_all.float(), dim=-1)
                    q_means = q_sorted.mean(dim=-1)
                    _, worst_idx = torch.topk(q_means, k=min(2, n_critics), dim=-1, largest=False)
                    gather_idx = worst_idx.unsqueeze(-1).expand(-1, -1, n_quantiles)
                    next_q_min = torch.gather(q_sorted, 1, gather_idx).mean(dim=1)

                    alpha = log_alpha.exp().detach()
                    target_q = b_rew.unsqueeze(-1) + (1.0 - b_done.unsqueeze(-1)) * gamma * (
                        next_q_min - alpha * next_logp.unsqueeze(-1)
                    )

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    enc_c = critic.encode(b_cwin, b_cport)
                    pred_q = critic.forward_from_enc(enc_c, b_act)
                c_loss = quantile_huber_loss(pred_q, target_q, taus, kappa=1.0)
                if not torch.isfinite(c_loss):
                    raise RuntimeError("Non-finite loss detected in critic v3")

                critic_opt.zero_grad(set_to_none=True)
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()
                last_c_loss = float(c_loss.item())

                for p in critic.parameters():
                    p.requires_grad_(False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    _, pi_asq, pi_logp = actor(b_cwin, b_cport, deterministic=False)
                    q_pi = critic.forward_from_enc(enc_c.detach(), pi_asq)
                q_cvar = compute_risk_averse_q(q_pi, cvar_alpha=0.20, mean_weight=0.80)
                alpha_cur = log_alpha.exp().detach()
                a_loss = (alpha_cur * pi_logp - q_cvar).mean()
                if not torch.isfinite(a_loss):
                    raise RuntimeError("Non-finite loss detected in actor v3")

                actor_opt.zero_grad(set_to_none=True)
                a_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                actor_opt.step()
                last_a_loss = float(a_loss.item())

                for p in critic.parameters():
                    p.requires_grad_(True)

                alpha_loss = -(log_alpha.exp() * (pi_logp.detach() + target_entropy)).mean()
                alpha_opt.zero_grad(set_to_none=True)
                alpha_loss.backward()
                alpha_opt.step()
                with torch.no_grad():
                    log_alpha.clamp_(math.log(1e-4), math.log(0.02))

                with torch.no_grad():
                    for pt, p in zip(critic_target.parameters(), critic.parameters()):
                        pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)

        if steps_done >= next_eval or steps_done >= total_steps:
            actor.eval()
            critic.eval()

            def _val_fn(win: torch.Tensor, port: torch.Tensor) -> torch.Tensor:
                w_raw, a_sq = actor.act_deterministic(win, port)
                q_v = critic(win, port, a_sq)
                q_cash = critic(win, port, make_cash_action(a_sq))
                c_scale = compute_certainty_scale(q_v, q_cash).unsqueeze(-1)
                return clip_asymmetric_weights(
                    w_raw * c_scale,
                    max_long=max_long,
                    max_short=max_short,
                    max_leverage=max_leverage,
                )

            val_res = run_deterministic_eval_v2(
                actor_fn=_val_fn,
                features=feat_val,
                exec_ret=ret_val,
                exec_fund=fund_val,
                start_idx=fold.val_start_idx,
                end_idx=fold.val_end_idx,
                c_rt=0.0020,
                lag_bars=0,
                deadband=deadband,
                decision_stride=decision_stride,
                max_leverage=max_leverage,
                max_asset_weight=max_long,
                lookback=lookback,
            )
            score = _val_composite_score(val_res.sharpe_annualized, val_res.max_drawdown_pct / 100.0)
            elapsed = max(time.perf_counter() - t0, 1e-6)
            sps = steps_done / elapsed

            eligible = (val_res.total_rebalances >= min_val_rebalances) and (val_res.avg_gross_leverage >= 0.10)
            save_now = (eligible and score > best_eligible_score) or (
                not has_eligible and steps_done >= total_steps
            )
            if save_now:
                if eligible:
                    best_eligible_score = score
                    has_eligible = True
                torch.save(
                    {
                        "fold_id": fold.fold_id,
                        "fold_name": fold.name,
                        "seed": seed,
                        "steps_done": steps_done,
                        "eligible": eligible,
                        "actor_state_dict": actor.state_dict(),
                        "critic_state_dict": critic.state_dict(),
                        "scaler_median": scaler_med,
                        "scaler_iqr": scaler_iqr,
                        "val_metrics": {
                            "val_return_pct": val_res.total_return_pct,
                            "val_sharpe": val_res.sharpe_annualized,
                            "val_max_dd_pct": val_res.max_drawdown_pct,
                            "val_rebalances": val_res.total_rebalances,
                            "val_avg_gross_lev": val_res.avg_gross_leverage,
                            "val_score": score,
                        },
                    },
                    ckpt_path,
                )

            rec = {
                "ts_utc": datetime.now(timezone.utc).isoformat(),
                "fold_id": fold.fold_id,
                "seed": seed,
                "steps_done": steps_done,
                "sps": round(sps, 1),
                "c_loss": round(last_c_loss, 4),
                "a_loss": round(last_a_loss, 4),
                "alpha": round(float(log_alpha.exp().item()), 5),
                "val_ret_pct": val_res.total_return_pct,
                "val_sr": val_res.sharpe_annualized,
                "val_dd_pct": val_res.max_drawdown_pct,
                "val_reb": val_res.total_rebalances,
                "val_lev": val_res.avg_gross_leverage,
                "eligible": eligible,
                "best_score": round(best_eligible_score if has_eligible else score, 4),
            }
            with progress_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"[v3 F{fold.fold_id} S{seed}] step={steps_done:,} sps={sps:,.0f} "
                f"c={last_c_loss:.2f} val={val_res.total_return_pct:+.1f}% SR={val_res.sharpe_annualized:+.2f} "
                f"DD={val_res.max_drawdown_pct:.1f}% reb={val_res.total_rebalances} "
                f"lev={val_res.avg_gross_leverage:.2f}x elig={eligible}",
                flush=True,
            )
            next_eval += eval_every

    pbar.close()
    return ckpt_path


@torch.no_grad()
def evaluate_stitched_oos_v3(
    folds: list[FoldSpec],
    raw_features: np.ndarray,
    feature_names: list[str] | np.ndarray,
    exec_ret: np.ndarray,
    exec_fund: np.ndarray,
    aux_ret_6b: np.ndarray,
    aux_ret_18b: np.ndarray,
    timestamps_ms: np.ndarray,
    ckpt_map: dict[int, list[Path]],
    device: torch.device,
    decision_stride: int = 6,
    deadband: float = 0.08,
    max_long: float = 2.0,
    max_short: float = 0.75,
    max_leverage: float = 2.5,
    lgbm_estimators: int = 120,
) -> dict[str, Any]:
    """Evalúa ensamble 5-seed v3 + baselines causales LightGBM y Trend-BTC sobre 2024-2026."""
    n_assets = raw_features.shape[1]
    meta_base = select_meta_features(raw_features, feature_names)
    fnames = [str(x) for x in feature_names]
    idx_btc_sma120 = fnames.index("btc_dist_sma120") if "btc_dist_sma120" in fnames else 0
    idx_btc_sma300 = fnames.index("btc_dist_sma300") if "btc_dist_sma300" in fnames else 0
    idx_sma120 = fnames.index("dist_sma120") if "dist_sma120" in fnames else 0

    scenarios = {
        "qrsac_v3_20bps": {"c_rt": 0.0020, "lag": 0, "min_w": 0.0},
        "qrsac_v3_40bps_2x": {"c_rt": 0.0040, "lag": 0, "min_w": 0.0},
        "qrsac_v3_lag1_4h": {"c_rt": 0.0020, "lag": 1, "min_w": 0.0},
        "qrsac_v3_50usd_min10_5": {"c_rt": 0.0020, "lag": 0, "min_w": 0.21},
    }
    stitched_rets: dict[str, list[np.ndarray]] = {k: [] for k in scenarios}
    stitched_rebal: dict[str, int] = {k: 0 for k in scenarios}
    bh_rets: list[np.ndarray] = []
    lgbm_ls_rets: list[np.ndarray] = []
    trend_flex_rets: list[np.ndarray] = []
    lgbm_ls_reb = 0
    trend_flex_reb = 0
    fold_reports: list[dict[str, Any]] = []
    oos_ts_start: int | None = None
    oos_ts_end: int | None = None

    for fold in folds:
        paths = ckpt_map.get(fold.fold_id, [])
        if not paths:
            continue

        priors = compute_causal_lgbm_priors(
            raw_features,
            aux_ret_6b,
            aux_ret_18b,
            train_end_idx=fold.train_end_idx,
            n_estimators=lgbm_estimators,
        )
        fold_meta_raw = np.concatenate([meta_base, priors], axis=-1)
        n_features_total = fold_meta_raw.shape[2]

        actors: list[AsymmetricLeverageActor] = []
        critics: list[CompactBatchedCriticEnsemble] = []
        med_ref = iqr_ref = None
        for p in paths:
            ckpt = torch.load(p, map_location=device, weights_only=False)
            actor = AsymmetricLeverageActor(
                n_assets=n_assets,
                n_features=n_features_total,
                max_long=max_long,
                max_short=max_short,
                max_leverage=max_leverage,
            ).to(device)
            critic = CompactBatchedCriticEnsemble(
                n_assets=n_assets,
                n_features=n_features_total,
            ).to(device)
            actor.load_state_dict(ckpt["actor_state_dict"])
            critic.load_state_dict(ckpt["critic_state_dict"])
            actor.eval()
            critic.eval()
            actors.append(actor)
            critics.append(critic)
            if med_ref is None:
                med_ref = ckpt["scaler_median"]
                iqr_ref = ckpt["scaler_iqr"]

        norm_f = (fold_meta_raw.astype(np.float64) - med_ref.reshape(1, 1, -1)) / np.maximum(
            iqr_ref.reshape(1, 1, -1), 1e-4
        )
        norm_f = np.clip(np.nan_to_num(norm_f, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0).astype(np.float32)

        feat_t = torch.tensor(norm_f[: fold.test_end_idx], device=device, dtype=torch.float32)
        ret_t = torch.tensor(exec_ret[: fold.test_end_idx], device=device, dtype=torch.float32)
        fund_t = torch.tensor(exec_fund[: fold.test_end_idx], device=device, dtype=torch.float32)

        def ensemble_fn(
            win: torch.Tensor,
            port: torch.Tensor,
            _actors: list[AsymmetricLeverageActor] = actors,
            _critics: list[CompactBatchedCriticEnsemble] = critics,
        ) -> torch.Tensor:
            ws = []
            cs = []
            for a, c in zip(_actors, _critics):
                w_s, a_sq = a.act_deterministic(win, port)
                q_s = c(win, port, a_sq)
                q_cash_s = c(win, port, make_cash_action(a_sq))
                ws.append(w_s)
                cs.append(compute_certainty_scale(q_s, q_cash_s))
            w_stack = torch.stack(ws, dim=0)
            w_mean = w_stack.mean(dim=0)
            if len(_actors) > 1:
                w_std = w_stack.std(dim=0, unbiased=False).mean(dim=-1, keepdim=True)
                consensus = torch.clamp(1.0 - w_std / 0.8, min=0.35, max=1.0)
            else:
                consensus = torch.ones((w_mean.shape[0], 1), device=w_mean.device)
            c_critic = torch.stack(cs, dim=0).mean(dim=0).unsqueeze(-1)
            return clip_asymmetric_weights(
                w_mean * consensus * c_critic,
                max_long=max_long,
                max_short=max_short,
                max_leverage=max_leverage,
            )

        if oos_ts_start is None:
            oos_ts_start = int(timestamps_ms[fold.test_start_idx])
        oos_ts_end = int(timestamps_ms[fold.test_end_idx - 1])

        f_rep: dict[str, Any] = {
            "fold_id": fold.fold_id,
            "fold_name": fold.name,
            "test_start_utc": datetime.fromtimestamp(timestamps_ms[fold.test_start_idx] / 1000, tz=timezone.utc).isoformat(),
            "test_end_utc": datetime.fromtimestamp(timestamps_ms[fold.test_end_idx - 1] / 1000, tz=timezone.utc).isoformat(),
            "n_seeds": len(actors),
        }

        for sc_name, sc_cfg in scenarios.items():
            res = run_deterministic_eval_v2(
                actor_fn=ensemble_fn,
                features=feat_t,
                exec_ret=ret_t,
                exec_fund=fund_t,
                start_idx=fold.test_start_idx,
                end_idx=fold.test_end_idx,
                c_rt=sc_cfg["c_rt"],
                lag_bars=sc_cfg["lag"],
                deadband=deadband,
                decision_stride=decision_stride,
                max_leverage=max_leverage,
                max_asset_weight=max_long,
                min_notional_weight=sc_cfg["min_w"],
                lookback=1,
            )
            stitched_rets[sc_name].append(res.bar_returns)
            stitched_rebal[sc_name] += res.total_rebalances
            f_rep[sc_name] = {
                "total_return_pct": res.total_return_pct,
                "sharpe_annualized": res.sharpe_annualized,
                "max_drawdown_pct": res.max_drawdown_pct,
                "calmar_ratio": res.calmar_ratio,
                "total_rebalances": res.total_rebalances,
                "avg_gross_leverage": res.avg_gross_leverage,
                "avg_net_exposure": res.avg_net_exposure,
                "pct_bars_cash": res.pct_bars_cash,
                "pct_bars_long": res.pct_bars_long,
                "pct_bars_short": res.pct_bars_short,
                "long_pnl_contrib_pct": res.long_pnl_contrib,
                "short_pnl_contrib_pct": res.short_pnl_contrib,
            }

        # Baselines causales comparativos sobre el mismo tramo
        p_tr = priors[: fold.train_end_idx, :, 1]
        p_std = max(float(np.std(p_tr)), 1e-4)
        p_norm = priors[:, :, 1] / p_std
        base_feat_t = torch.tensor(
            np.concatenate([raw_features, p_norm[:, :, None]], axis=-1)[: fold.test_end_idx],
            device=device,
            dtype=torch.float32,
        )

        def _lgbm_ls_fn(win: torch.Tensor, port: torch.Tensor) -> torch.Tensor:
            pred = win[:, -1, :, -1]
            return torch.where(
                pred.abs() > 0.5,
                torch.sign(pred) * torch.clamp(pred.abs() - 0.5, 0.0, 1.0) * 0.5,
                torch.zeros_like(pred),
            )

        def _trend_flex_fn(win: torch.Tensor, port: torch.Tensor) -> torch.Tensor:
            last = win[:, -1, :, :]
            pred = last[:, :, -1]
            btc_tr = last[:, 0, idx_btc_sma120].unsqueeze(-1)
            btc_tr50 = last[:, 0, idx_btc_sma300].unsqueeze(-1)
            a_tr = last[:, :, idx_sma120]
            bull = ((btc_tr > 0.0) & (a_tr > 0.0)).float()
            strong = ((btc_tr > 0.02) & (btc_tr50 > 0.0) & (pred > 0.2)).float()
            return 0.5 * bull + 0.5 * strong * torch.clamp(pred, 0.0, 2.0)

        res_lgbm = run_deterministic_eval_v2(
            _lgbm_ls_fn, base_feat_t, ret_t, fund_t, fold.test_start_idx, fold.test_end_idx,
            c_rt=0.0020, deadband=deadband, decision_stride=decision_stride, max_leverage=2.0, max_asset_weight=1.5, lookback=1,
        )
        res_trend = run_deterministic_eval_v2(
            _trend_flex_fn, base_feat_t, ret_t, fund_t, fold.test_start_idx, fold.test_end_idx,
            c_rt=0.0020, deadband=deadband, decision_stride=decision_stride, max_leverage=2.0, max_asset_weight=1.5, lookback=1,
        )
        lgbm_ls_rets.append(res_lgbm.bar_returns)
        trend_flex_rets.append(res_trend.bar_returns)
        lgbm_ls_reb += res_lgbm.total_rebalances
        trend_flex_reb += res_trend.total_rebalances

        ew_vec = torch.tensor([[1.0 / n_assets] * n_assets], device=device, dtype=torch.float32)
        bh_res = run_deterministic_eval_v2(
            lambda w, p, _ew=ew_vec: _ew.expand(w.shape[0], -1),
            feat_t, ret_t, fund_t, fold.test_start_idx, fold.test_end_idx,
            c_rt=0.0020, lag_bars=0, deadband=0.03, decision_stride=1, max_leverage=1.0, max_asset_weight=1.0, lookback=1,
        )
        bh_rets.append(bh_res.bar_returns)
        f_rep["buy_and_hold_ew"] = {
            "total_return_pct": bh_res.total_return_pct,
            "sharpe_annualized": bh_res.sharpe_annualized,
            "max_drawdown_pct": bh_res.max_drawdown_pct,
        }
        fold_reports.append(f_rep)

    summary: dict[str, Any] = {
        "oos_start_utc": datetime.fromtimestamp(oos_ts_start / 1000, tz=timezone.utc).isoformat() if oos_ts_start else "",
        "oos_end_utc": datetime.fromtimestamp(oos_ts_end / 1000, tz=timezone.utc).isoformat() if oos_ts_end else "",
        "folds": fold_reports,
        "stitched_oos": {},
    }
    n_trials_total = sum(len(v) for v in ckpt_map.values())
    for sc_name, parts in stitched_rets.items():
        if not parts:
            continue
        concat_r = np.concatenate(parts)
        sc_sum = _summarize_curve(concat_r, stitched_rebal[sc_name])
        sc_sum["dsr"] = round(
            compute_deflated_sharpe_ratio(concat_r, n_trials=max(n_trials_total, 2), periods_per_year=2190.0),
            4,
        )
        summary["stitched_oos"][sc_name] = sc_sum

    if lgbm_ls_rets:
        summary["stitched_oos"]["lgbm_long_short_1x"] = _summarize_curve(np.concatenate(lgbm_ls_rets), lgbm_ls_reb)
    if trend_flex_rets:
        summary["stitched_oos"]["trend_btc_confirm_flex_2x"] = _summarize_curve(
            np.concatenate(trend_flex_rets), trend_flex_reb
        )
    if bh_rets:
        summary["stitched_oos"]["buy_and_hold_ew"] = _summarize_curve(np.concatenate(bh_rets), len(bh_rets))

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="THERMOS QR-SAC v3 Compact Meta-Alpha Trainer")
    p.add_argument("--data", type=str, default="data/processed/panel_4h_v2_tensors_2021_2026.npz")
    p.add_argument("--out-dir", type=str, default="artifacts/qrsac_v3_run1")
    p.add_argument("--total-steps", type=int, default=400_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--decision-stride", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--buffer-capacity", type=int, default=300_000)
    p.add_argument("--updates-per-rollout", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--warmup-steps", type=int, default=15_360)
    p.add_argument("--deadband", type=float, default=0.08)
    p.add_argument("--max-long", type=float, default=2.0)
    p.add_argument("--max-short", type=float, default=0.75)
    p.add_argument("--max-leverage", type=float, default=2.5)
    p.add_argument("--min-val-rebalances", type=int, default=10)
    p.add_argument("--lgbm-estimators", type=int, default=120)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.smoke_test:
        args.total_steps = 2048
        args.num_envs = 16
        args.decision_stride = 2
        args.batch_size = 32
        args.buffer_capacity = 4096
        args.updates_per_rollout = 2
        args.eval_every = 1024
        args.warmup_steps = 128
        args.seeds = [0]
        args.folds = [3]
        args.min_val_rebalances = 0
        args.lgbm_estimators = 20

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(args.data)
    timestamps_ms = npz["timestamps_ms"]
    raw_features = npz["features"]
    feature_names = npz["feature_names"]
    exec_ret = npz["exec_ret"]
    exec_fund = npz["exec_fund"]
    aux_ret_6b = npz["aux_ret_6b"]
    aux_ret_18b = npz["aux_ret_18b"]

    meta_base = select_meta_features(raw_features, feature_names)
    all_folds = build_walkforward_folds(timestamps_ms, purge_bars=18, lookback=24)
    selected_folds = [f for f in all_folds if f.fold_id in args.folds]
    if not selected_folds and args.smoke_test:
        selected_folds = [all_folds[-1]]

    print(
        f"=== THERMOS QR-SAC v3 | device={device} | folds={[f.fold_id for f in selected_folds]} "
        f"| seeds={args.seeds} | steps/run={args.total_steps:,} | F_meta=14 | stride={args.decision_stride} "
        f"| lev=[-{args.max_short}, +{args.max_long}], gross<={args.max_leverage} ===",
        flush=True,
    )

    ckpt_map: dict[int, list[Path]] = {}
    for fold in selected_folds:
        priors = compute_causal_lgbm_priors(
            raw_features,
            aux_ret_6b,
            aux_ret_18b,
            train_end_idx=fold.train_end_idx,
            n_estimators=args.lgbm_estimators,
        )
        fold_meta = np.concatenate([meta_base, priors], axis=-1)
        norm_features, med, iqr = fit_robust_scaler_train_only(fold_meta, fold.train_end_idx)
        ckpt_map[fold.fold_id] = []
        for seed in args.seeds:
            ckpt = train_single_seed_fold_v3(
                fold=fold,
                seed=seed,
                norm_features=norm_features,
                exec_ret=exec_ret,
                exec_fund=exec_fund,
                scaler_med=med,
                scaler_iqr=iqr,
                out_dir=out_dir,
                device=device,
                total_steps=args.total_steps,
                num_envs=args.num_envs,
                decision_stride=args.decision_stride,
                batch_size=args.batch_size,
                buffer_capacity=args.buffer_capacity,
                updates_per_rollout=args.updates_per_rollout,
                eval_every=args.eval_every,
                warmup_steps=args.warmup_steps,
                deadband=args.deadband,
                max_long=args.max_long,
                max_short=args.max_short,
                max_leverage=args.max_leverage,
                min_val_rebalances=args.min_val_rebalances,
            )
            ckpt_map[fold.fold_id].append(ckpt)

    summary = evaluate_stitched_oos_v3(
        folds=selected_folds,
        raw_features=raw_features,
        feature_names=feature_names,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        aux_ret_6b=aux_ret_6b,
        aux_ret_18b=aux_ret_18b,
        timestamps_ms=timestamps_ms,
        ckpt_map=ckpt_map,
        device=device,
        decision_stride=args.decision_stride,
        deadband=args.deadband,
        max_long=args.max_long,
        max_short=args.max_short,
        max_leverage=args.max_leverage,
        lgbm_estimators=args.lgbm_estimators,
    )
    summary_path = out_dir / "oos_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AUDITORIA OOS v3 FINAL ===", flush=True)
    print(json.dumps(summary["stitched_oos"], indent=2), flush=True)


if __name__ == "__main__":
    main()
