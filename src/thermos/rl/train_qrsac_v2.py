"""Entrenador Walk-Forward Purgado v2: LightGBM Priors Causales + QR-SAC Batched Long/Short + Apalancamiento Flexible."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore", category=UserWarning)
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from lightgbm import LGBMRegressor
from tqdm import tqdm

from thermos.rl.gpu_portfolio_env_v2 import GPUPortfolioEnvV2, run_deterministic_eval_v2
from thermos.rl.qrsac_network import (
    GPURingReplayBuffer,
    compute_risk_averse_q,
    quantile_huber_loss,
)
from thermos.rl.qrsac_v2 import (
    BatchedQuantileCriticEnsemble,
    SignedLeverageActor,
    compute_certainty_scale,
)
from thermos.rl.train_qrsac_walkforward import (
    FoldSpec,
    _set_seed,
    _summarize_curve,
    _val_composite_score,
    build_walkforward_folds,
    fit_robust_scaler_train_only,
)
from thermos.validation.stats_audit import compute_deflated_sharpe_ratio


def compute_causal_lgbm_priors(
    raw_features: np.ndarray,
    aux_ret_6b: np.ndarray,
    aux_ret_18b: np.ndarray,
    train_end_idx: int,
    purge_bars: int = 19,
    n_estimators: int = 120,
    seed: int = 42,
) -> np.ndarray:
    """Genera 2 priors OOF causales (pred_ret_6b, pred_ret_18b) estrictamente en [:train_end_idx] sin fuga."""
    t_total, n_assets, n_feat = raw_features.shape
    train_usable = max(train_end_idx - purge_bars, 20)

    # Construir matriz pooled con asset_id [0, 1, 2]
    asset_ids = np.broadcast_to(np.arange(n_assets, dtype=np.float32)[None, :, None], (t_total, n_assets, 1))
    x_all = np.concatenate([raw_features.astype(np.float32), asset_ids], axis=-1)  # [T, N, F+1]

    preds = np.zeros((t_total, n_assets, 2), dtype=np.float32)

    def _make_model() -> LGBMRegressor:
        return LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=30,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )

    # 5 bloques cronológicos dentro de Train para predicciones OOF purgadas (0 fuga en Train)
    n_blocks = 5
    block_edges = np.linspace(0, train_end_idx, n_blocks + 1, dtype=int)

    for h_idx, target_arr in enumerate([aux_ret_6b, aux_ret_18b]):
        for b in range(1, n_blocks):
            b_start, b_end = int(block_edges[b]), int(block_edges[b + 1])
            tr_cut = b_start - purge_bars
            if tr_cut < 30 or b_end <= b_start:
                continue
            x_tr = x_all[:tr_cut].reshape(-1, n_feat + 1)
            y_tr = target_arr[:tr_cut].reshape(-1)
            model = _make_model()
            model.fit(x_tr, y_tr)
            x_val = x_all[b_start:b_end].reshape(-1, n_feat + 1)
            preds[b_start:b_end, :, h_idx] = model.predict(x_val).reshape(b_end - b_start, n_assets).astype(np.float32)

        # Modelo final del fold entrenado en [:train_end_idx - purge_bars] para Val + Test
        if train_usable >= 30 and train_end_idx < t_total:
            x_full = x_all[:train_usable].reshape(-1, n_feat + 1)
            y_full = target_arr[:train_usable].reshape(-1)
            model_full = _make_model()
            model_full.fit(x_full, y_full)
            x_oos = x_all[train_end_idx:].reshape(-1, n_feat + 1)
            preds[train_end_idx:, :, h_idx] = (
                model_full.predict(x_oos).reshape(t_total - train_end_idx, n_assets).astype(np.float32)
            )

    return np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)


def train_single_seed_fold_v2(
    fold: FoldSpec,
    seed: int,
    norm_features: np.ndarray,
    exec_ret: np.ndarray,
    exec_fund: np.ndarray,
    aux_targets: np.ndarray,
    scaler_med: np.ndarray,
    scaler_iqr: np.ndarray,
    out_dir: Path,
    device: torch.device,
    total_steps: int = 300_000,
    num_envs: int = 1024,
    lookback: int = 24,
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
    deadband: float = 0.15,
    max_leverage: float = 3.0,
    max_asset_weight: float = 2.0,
    aux_weight: float = 0.25,
    use_compile: bool = False,
) -> Path:
    """Entrena un agente QR-SAC v2 para un (fold, seed) con early-stopping estricto en Validación."""
    _set_seed(seed + fold.fold_id * 100)
    n_assets = norm_features.shape[1]
    n_features = norm_features.shape[2]

    feat_train = torch.tensor(norm_features[: fold.train_end_idx], device=device, dtype=torch.float32)
    ret_train = torch.tensor(exec_ret[: fold.train_end_idx], device=device, dtype=torch.float32)
    fund_train = torch.tensor(exec_fund[: fold.train_end_idx], device=device, dtype=torch.float32)
    aux_train = torch.tensor(aux_targets[: fold.train_end_idx], device=device, dtype=torch.float32)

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
        max_asset_weight=max_asset_weight,
        train_mode=True,
        device=device,
    )

    actor = SignedLeverageActor(
        n_assets=n_assets,
        n_features=n_features,
        lookback=lookback,
        max_leverage=max_leverage,
        max_asset_weight=max_asset_weight,
    ).to(device)
    critic = BatchedQuantileCriticEnsemble(
        n_assets=n_assets,
        n_features=n_features,
        lookback=lookback,
        n_critics=n_critics,
        n_quantiles=n_quantiles,
    ).to(device)

    critic_target = copy.deepcopy(critic).to(device)
    for p in critic_target.parameters():
        p.requires_grad_(False)

    if use_compile and device.type == "cuda":
        try:
            actor = torch.compile(actor, mode="reduce-overhead")  # type: ignore[assignment]
            critic = torch.compile(critic, mode="reduce-overhead")  # type: ignore[assignment]
        except Exception as exc:
            print(f"[WARN] torch.compile fallback a eager: {exc}", flush=True)

    actor_opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-3)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-3)

    target_entropy = -2.0
    log_alpha = torch.tensor(math.log(0.02), device=device, dtype=torch.float32, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)

    taus = (torch.arange(n_quantiles, device=device, dtype=torch.float32) + 0.5) / n_quantiles
    replay = GPURingReplayBuffer(
        capacity=buffer_capacity,
        port_dim=env.port_dim,
        act_dim=n_assets + 1,
        device=device,
    )

    use_amp = device.type == "cuda"
    ckpt_path = out_dir / f"best_fold{fold.fold_id}_seed{seed}.pt"
    progress_path = out_dir / "progress.jsonl"
    purge_aux_cut = max(fold.train_end_idx - 19, 1)

    obs_win, obs_port = env.reset_all()
    sticky_u = torch.randn((num_envs, n_assets + 1), device=device) * 1.2
    steps_done = 0
    next_eval = eval_every
    best_score = -1e9

    t0 = time.perf_counter()
    pbar = tqdm(
        total=total_steps,
        desc=f"v2 Fold {fold.fold_id} ({fold.name}) Seed {seed}",
        unit="step",
        dynamic_ncols=True,
    )
    last_c_loss = 0.0
    last_a_loss = 0.0
    last_aux_loss = 0.0

    while steps_done < total_steps:
        actor.eval()
        with torch.no_grad():
            if steps_done < warmup_steps:
                resample_mask = torch.rand((num_envs, 1), device=device) < (1.0 / 3.0)
                half = num_envs // 2
                u_rand = torch.randn((num_envs, n_assets + 1), device=device) * 1.2
                # Mitad guiada por prior LightGBM causal (RLPD warmup con trayectorias reales Long/Short)
                if num_envs >= 2:
                    prior_sig = obs_win[half:, -1, :, -1]  # lgbm_pred_18b normalizado en [N_half, 3]
                    u_dir_prior = torch.clamp(prior_sig * 1.2 + torch.randn_like(prior_sig) * 0.4, -3.0, 3.0)
                    u_lev_prior = torch.randn((num_envs - half, 1), device=device) * 0.7
                    u_prior = torch.cat([u_dir_prior, u_lev_prior], dim=-1)
                    u_cand = torch.cat([u_rand[:half], u_prior], dim=0)
                else:
                    u_cand = u_rand
                sticky_u = torch.where(resample_mask, u_cand, sticky_u)
                d = torch.tanh(sticky_u[:, :n_assets])
                g = torch.sigmoid(sticky_u[:, n_assets:])
                a_sq = torch.cat([d, g], dim=-1)
                norm = torch.clamp(torch.abs(d).sum(dim=-1, keepdim=True), min=0.5)
                w_target = torch.clamp((d / norm) * (g * max_leverage), -max_asset_weight, max_asset_weight)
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
                b_ct, b_cwin, b_cport, b_act, b_rew, b_nwin, b_nport, b_done = replay.sample_with_t(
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
                    enc_c, aux_pred = critic.encode_with_aux(b_cwin, b_cport)
                    pred_q = critic.forward_from_enc(enc_c, b_act)

                q_loss = quantile_huber_loss(pred_q, target_q, taus, kappa=1.0)
                aux_tgt = aux_train[b_ct] * 10.0  # [B, N, 3]
                aux_mask = (b_ct < purge_aux_cut).to(torch.float32).view(-1, 1, 1)
                aux_loss = (
                    F.smooth_l1_loss(aux_pred, aux_tgt, beta=0.5, reduction="none") * aux_mask
                ).mean()
                c_loss = q_loss + aux_weight * aux_loss

                if not torch.isfinite(c_loss):
                    raise RuntimeError("Non-finite loss detected in critic v2")

                critic_opt.zero_grad(set_to_none=True)
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()
                last_c_loss = float(q_loss.item())
                last_aux_loss = float(aux_loss.item())

                for p in critic.parameters():
                    p.requires_grad_(False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    _, pi_asq, pi_logp = actor(b_cwin, b_cport, deterministic=False)
                    q_pi = critic.forward_from_enc(enc_c.detach(), pi_asq)
                q_cvar = compute_risk_averse_q(q_pi, cvar_alpha=0.20, mean_weight=0.80)
                alpha_cur = log_alpha.exp().detach()
                a_loss = (alpha_cur * pi_logp - q_cvar).mean()
                if not torch.isfinite(a_loss):
                    raise RuntimeError("Non-finite loss detected in actor v2")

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
                    log_alpha.clamp_(math.log(1e-4), math.log(0.05))

                with torch.no_grad():
                    for pt, p in zip(critic_target.parameters(), critic.parameters()):
                        pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)

        if steps_done >= next_eval or steps_done >= total_steps:
            raw_actor = getattr(actor, "_orig_mod", actor)
            raw_critic = getattr(critic, "_orig_mod", critic)
            raw_actor.eval()
            raw_critic.eval()

            def _val_fn(win: torch.Tensor, port: torch.Tensor) -> torch.Tensor:
                w_raw, a_sq = raw_actor.act_deterministic(win, port)
                q_v = raw_critic(win, port, a_sq)
                q_cash = raw_critic(win, port, torch.zeros_like(a_sq))
                c_scale = compute_certainty_scale(q_v, q_cash).unsqueeze(-1)
                return w_raw * c_scale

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
                max_asset_weight=max_asset_weight,
                lookback=lookback,
            )
            score = _val_composite_score(val_res.sharpe_annualized, val_res.max_drawdown_pct / 100.0)
            elapsed = max(time.perf_counter() - t0, 1e-6)
            sps = steps_done / elapsed

            if score > best_score or not ckpt_path.exists():
                best_score = score
                raw_actor = getattr(actor, "_orig_mod", actor)
                raw_critic = getattr(critic, "_orig_mod", critic)
                torch.save(
                    {
                        "fold_id": fold.fold_id,
                        "fold_name": fold.name,
                        "seed": seed,
                        "steps_done": steps_done,
                        "actor_state_dict": raw_actor.state_dict(),
                        "critic_state_dict": raw_critic.state_dict(),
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
                "aux_loss": round(last_aux_loss, 4),
                "a_loss": round(last_a_loss, 4),
                "alpha": round(float(log_alpha.exp().item()), 5),
                "val_ret_pct": val_res.total_return_pct,
                "val_sr": val_res.sharpe_annualized,
                "val_dd_pct": val_res.max_drawdown_pct,
                "val_reb": val_res.total_rebalances,
                "val_lev": val_res.avg_gross_leverage,
                "best_score": round(best_score, 4),
            }
            with progress_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"[v2 F{fold.fold_id} S{seed}] step={steps_done:,} sps={sps:,.0f} "
                f"c={last_c_loss:.2f} aux={last_aux_loss:.3f} val={val_res.total_return_pct:+.1f}% "
                f"SR={val_res.sharpe_annualized:+.2f} DD={val_res.max_drawdown_pct:.1f}% "
                f"reb={val_res.total_rebalances} lev={val_res.avg_gross_leverage:.2f}x best={best_score:+.2f}",
                flush=True,
            )
            next_eval += eval_every

    pbar.close()
    return ckpt_path


@torch.no_grad()
def evaluate_stitched_oos_v2(
    folds: list[FoldSpec],
    raw_features: np.ndarray,
    exec_ret: np.ndarray,
    exec_fund: np.ndarray,
    aux_ret_6b: np.ndarray,
    aux_ret_18b: np.ndarray,
    timestamps_ms: np.ndarray,
    ckpt_map: dict[int, list[Path]],
    device: torch.device,
    lookback: int = 24,
    decision_stride: int = 6,
    deadband: float = 0.15,
    max_leverage: float = 3.0,
    max_asset_weight: float = 2.0,
    lgbm_estimators: int = 120,
) -> dict[str, Any]:
    """Evalúa ensamble v2 multi-seed con consenso + certidumbre epistémica y escenarios completos."""
    n_assets = raw_features.shape[1]

    scenarios = {
        "qrsac_v2_20bps": {"c_rt": 0.0020, "lag": 0, "min_w": 0.0},
        "qrsac_v2_40bps_2x": {"c_rt": 0.0040, "lag": 0, "min_w": 0.0},
        "qrsac_v2_lag1_4h": {"c_rt": 0.0020, "lag": 1, "min_w": 0.0},
        "qrsac_v2_50usd_min10_5": {"c_rt": 0.0020, "lag": 0, "min_w": 0.21},
    }
    stitched_rets: dict[str, list[np.ndarray]] = {k: [] for k in scenarios}
    stitched_rebal: dict[str, int] = {k: 0 for k in scenarios}
    bh_rets: list[np.ndarray] = []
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
        fold_raw = np.concatenate([raw_features, priors], axis=-1)
        n_features_total = fold_raw.shape[2]

        actors: list[SignedLeverageActor] = []
        critics: list[BatchedQuantileCriticEnsemble] = []
        med_ref = iqr_ref = None
        for p in paths:
            ckpt = torch.load(p, map_location=device, weights_only=False)
            actor = SignedLeverageActor(
                n_assets=n_assets,
                n_features=n_features_total,
                lookback=lookback,
                max_leverage=max_leverage,
                max_asset_weight=max_asset_weight,
            ).to(device)
            critic = BatchedQuantileCriticEnsemble(
                n_assets=n_assets,
                n_features=n_features_total,
                lookback=lookback,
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

        norm_f = (fold_raw.astype(np.float64) - med_ref.reshape(1, 1, -1)) / np.maximum(
            iqr_ref.reshape(1, 1, -1), 1e-4
        )
        norm_f = np.clip(np.nan_to_num(norm_f, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0).astype(np.float32)

        feat_t = torch.tensor(norm_f[: fold.test_end_idx], device=device, dtype=torch.float32)
        ret_t = torch.tensor(exec_ret[: fold.test_end_idx], device=device, dtype=torch.float32)
        fund_t = torch.tensor(exec_fund[: fold.test_end_idx], device=device, dtype=torch.float32)

        def ensemble_fn(
            win: torch.Tensor,
            port: torch.Tensor,
            _actors: list[SignedLeverageActor] = actors,
            _critics: list[BatchedQuantileCriticEnsemble] = critics,
        ) -> torch.Tensor:
            ws = []
            cs = []
            for a, c in zip(_actors, _critics):
                w_s, a_sq = a.act_deterministic(win, port)
                q_s = c(win, port, a_sq)
                q_cash_s = c(win, port, torch.zeros_like(a_sq))
                ws.append(w_s)
                cs.append(compute_certainty_scale(q_s, q_cash_s))
            w_stack = torch.stack(ws, dim=0)  # [S, B, N]
            w_mean = w_stack.mean(dim=0)
            if len(_actors) > 1:
                w_std = w_stack.std(dim=0, unbiased=False).mean(dim=-1, keepdim=True)
                consensus = torch.clamp(1.0 - w_std / 0.5, min=0.2, max=1.0)
            else:
                consensus = torch.ones((w_mean.shape[0], 1), device=w_mean.device)
            c_critic = torch.stack(cs, dim=0).mean(dim=0).unsqueeze(-1)
            return w_mean * consensus * c_critic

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
                max_asset_weight=max_asset_weight,
                min_notional_weight=sc_cfg["min_w"],
                lookback=lookback,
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

        ew_vec = torch.tensor([[1.0 / n_assets] * n_assets], device=device, dtype=torch.float32)
        bh_res = run_deterministic_eval_v2(
            actor_fn=lambda w, p, _ew=ew_vec: _ew.expand(w.shape[0], -1),
            features=feat_t,
            exec_ret=ret_t,
            exec_fund=fund_t,
            start_idx=fold.test_start_idx,
            end_idx=fold.test_end_idx,
            c_rt=0.0020,
            lag_bars=0,
            deadband=0.03,
            decision_stride=1,
            max_leverage=1.0,
            max_asset_weight=1.0,
            lookback=lookback,
        )
        bh_rets.append(bh_res.bar_returns)
        f_rep["buy_and_hold_ew"] = {
            "total_return_pct": bh_res.total_return_pct,
            "sharpe_annualized": bh_res.sharpe_annualized,
            "max_drawdown_pct": bh_res.max_drawdown_pct,
            "calmar_ratio": bh_res.calmar_ratio,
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

    if bh_rets:
        summary["stitched_oos"]["buy_and_hold_ew"] = _summarize_curve(np.concatenate(bh_rets), len(bh_rets))

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="THERMOS QR-SAC v2 Walk-Forward GPU Trainer")
    p.add_argument("--data", type=str, default="data/processed/panel_4h_v2_tensors_2021_2026.npz")
    p.add_argument("--out-dir", type=str, default="artifacts/qrsac_v2_run1")
    p.add_argument("--total-steps", type=int, default=300_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--decision-stride", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--buffer-capacity", type=int, default=300_000)
    p.add_argument("--updates-per-rollout", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--warmup-steps", type=int, default=15_360)
    p.add_argument("--deadband", type=float, default=0.15)
    p.add_argument("--max-leverage", type=float, default=3.0)
    p.add_argument("--lgbm-estimators", type=int, default=120)
    p.add_argument("--compile", action="store_true")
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
        args.lgbm_estimators = 20

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(args.data)
    timestamps_ms = npz["timestamps_ms"]
    raw_features = npz["features"]
    exec_ret = npz["exec_ret"]
    exec_fund = npz["exec_fund"]
    aux_ret_6b = npz["aux_ret_6b"]
    aux_ret_18b = npz["aux_ret_18b"]
    aux_vol_18b = npz["aux_vol_18b"]
    aux_targets = np.stack([aux_ret_6b, aux_ret_18b, aux_vol_18b], axis=-1).astype(np.float32)

    all_folds = build_walkforward_folds(timestamps_ms, purge_bars=18, lookback=24)
    selected_folds = [f for f in all_folds if f.fold_id in args.folds]
    if not selected_folds and args.smoke_test:
        selected_folds = [all_folds[-1]]

    print(
        f"=== THERMOS QR-SAC v2 | device={device} | folds={[f.fold_id for f in selected_folds]} "
        f"| seeds={args.seeds} | steps/run={args.total_steps:,} | num_envs={args.num_envs} "
        f"| stride={args.decision_stride} | max_lev={args.max_leverage} | deadband={args.deadband} | compile={args.compile} ===",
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
        fold_raw = np.concatenate([raw_features, priors], axis=-1)
        norm_features, med, iqr = fit_robust_scaler_train_only(fold_raw, fold.train_end_idx)
        ckpt_map[fold.fold_id] = []
        for seed in args.seeds:
            ckpt = train_single_seed_fold_v2(
                fold=fold,
                seed=seed,
                norm_features=norm_features,
                exec_ret=exec_ret,
                exec_fund=exec_fund,
                aux_targets=aux_targets,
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
                max_leverage=args.max_leverage,
                use_compile=args.compile,
            )
            ckpt_map[fold.fold_id].append(ckpt)

    summary = evaluate_stitched_oos_v2(
        folds=selected_folds,
        raw_features=raw_features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        aux_ret_6b=aux_ret_6b,
        aux_ret_18b=aux_ret_18b,
        timestamps_ms=timestamps_ms,
        ckpt_map=ckpt_map,
        device=device,
        decision_stride=args.decision_stride,
        deadband=args.deadband,
        max_leverage=args.max_leverage,
        lgbm_estimators=args.lgbm_estimators,
    )
    summary_path = out_dir / "oos_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AUDITORIA OOS v2 FINAL ===", flush=True)
    print(json.dumps(summary["stitched_oos"], indent=2), flush=True)


if __name__ == "__main__":
    main()
