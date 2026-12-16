"""Entrenamiento y Auditoría Walk-Forward Purgado para QR-SAC / CVaR-SAC Multi-Activo en GPU."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from thermos.rl.gpu_portfolio_env import GPUPortfolioEnv, run_deterministic_eval
from thermos.rl.qrsac_network import (
    GPURingReplayBuffer,
    QuantileCriticEnsemble,
    SimplexActor,
    compute_risk_averse_q,
    quantile_huber_loss,
)
from thermos.validation.stats_audit import compute_deflated_sharpe_ratio


@dataclass
class FoldSpec:
    fold_id: int
    name: str
    train_end_idx: int
    val_start_idx: int
    val_end_idx: int
    test_start_idx: int
    test_end_idx: int


def _utc_ms(year: int, month: int, day: int, hour: int = 23, minute: int = 59, sec: int = 59) -> int:
    return int(datetime(year, month, day, hour, minute, sec, tzinfo=timezone.utc).timestamp() * 1000)


def build_walkforward_folds(timestamps_ms: np.ndarray, purge_bars: int = 18, lookback: int = 24) -> list[FoldSpec]:
    """Construye los 3 Folds Walk-Forward Expandidos con purga de 72h (18 barras de 4h)."""
    ts = np.asarray(timestamps_ms, dtype=np.int64)
    n_total = len(ts)

    # Intentar calendario real 2021-2026
    if ts[0] < _utc_ms(2023, 6, 1) and ts[-1] > _utc_ms(2026, 2, 1):
        calendar = [
            (1, "2024_OOS", _utc_ms(2023, 6, 30), _utc_ms(2023, 12, 31), _utc_ms(2024, 12, 31)),
            (2, "2025_OOS", _utc_ms(2024, 6, 30), _utc_ms(2024, 12, 31), _utc_ms(2025, 12, 31)),
            (3, "2026_OOS", _utc_ms(2025, 6, 30), _utc_ms(2025, 12, 31), int(ts[-1]) + 1),
        ]
        folds: list[FoldSpec] = []
        for fid, name, tr_cut, val_cut, te_cut in calendar:
            tr_end = int(np.searchsorted(ts, tr_cut, side="right"))
            val_start = max(tr_end + purge_bars, lookback)
            val_end = int(np.searchsorted(ts, val_cut, side="right"))
            test_start = max(val_end + purge_bars, lookback)
            test_end = min(n_total - 1, int(np.searchsorted(ts, te_cut, side="right")))
            if tr_end > lookback + 10 and val_end > val_start + 10 and test_end > test_start + 10:
                folds.append(
                    FoldSpec(
                        fold_id=fid,
                        name=name,
                        train_end_idx=tr_end,
                        val_start_idx=val_start,
                        val_end_idx=val_end,
                        test_start_idx=test_start,
                        test_end_idx=test_end,
                    )
                )
        if folds:
            return folds

    # Fallback proporcional (para datasets sintéticos en tests unitarios)
    tr_end = max(int(n_total * 0.55), lookback + 20)
    val_start = tr_end + purge_bars
    val_end = min(n_total - 40, val_start + max(int(n_total * 0.18), 20))
    test_start = val_end + purge_bars
    test_end = n_total - 1
    return [
        FoldSpec(
            fold_id=1,
            name="SYNTH_OOS",
            train_end_idx=tr_end,
            val_start_idx=val_start,
            val_end_idx=val_end,
            test_start_idx=test_start,
            test_end_idx=test_end,
        )
    ]


def fit_robust_scaler_train_only(features: np.ndarray, train_end_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula mediana e IQR estrictamente en Train [:train_end_idx] y normaliza sin fuga."""
    train_slice = features[:train_end_idx].reshape(-1, features.shape[-1]).astype(np.float64)
    med = np.nanmedian(train_slice, axis=0)
    q75 = np.nanpercentile(train_slice, 75.0, axis=0)
    q25 = np.nanpercentile(train_slice, 25.0, axis=0)
    iqr = np.maximum(q75 - q25, 1e-4)

    norm = (features.astype(np.float64) - med.reshape(1, 1, -1)) / iqr.reshape(1, 1, -1)
    norm = np.clip(np.nan_to_num(norm, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0).astype(np.float32)
    return norm, med.astype(np.float32), iqr.astype(np.float32)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _val_composite_score(sharpe: float, max_dd: float) -> float:
    return float(sharpe - 0.5 * max(0.0, max_dd - 0.25))


def train_single_seed_fold(
    fold: FoldSpec,
    seed: int,
    norm_features: np.ndarray,
    exec_ret: np.ndarray,
    exec_fund: np.ndarray,
    scaler_med: np.ndarray,
    scaler_iqr: np.ndarray,
    out_dir: Path,
    device: torch.device,
    total_steps: int = 1_500_000,
    num_envs: int = 1024,
    lookback: int = 24,
    batch_size: int = 256,
    buffer_capacity: int = 300_000,
    updates_per_rollout: int = 8,
    eval_every: int = 100_000,
    warmup_steps: int = 10_000,
    lr: float = 3e-4,
    gamma: float = 0.995,
    tau_polyak: float = 0.005,
    n_quantiles: int = 32,
    n_critics: int = 4,
) -> Path:
    """Entrena un agente QR-SAC para un (fold, seed) con early-stopping estricto en Validación."""
    _set_seed(seed + fold.fold_id * 100)
    n_assets = norm_features.shape[1]
    n_features = norm_features.shape[2]

    # Tensores en dispositivo: Train ve SOLO [:train_end_idx], Val ve SOLO [:val_end_idx]
    feat_train = torch.tensor(norm_features[: fold.train_end_idx], device=device, dtype=torch.float32)
    ret_train = torch.tensor(exec_ret[: fold.train_end_idx], device=device, dtype=torch.float32)
    fund_train = torch.tensor(exec_fund[: fold.train_end_idx], device=device, dtype=torch.float32)

    feat_val = torch.tensor(norm_features[: fold.val_end_idx], device=device, dtype=torch.float32)
    ret_val = torch.tensor(exec_ret[: fold.val_end_idx], device=device, dtype=torch.float32)
    fund_val = torch.tensor(exec_fund[: fold.val_end_idx], device=device, dtype=torch.float32)

    env = GPUPortfolioEnv(
        features=feat_train,
        exec_ret=ret_train,
        exec_fund=fund_train,
        num_envs=num_envs,
        lookback=lookback,
        c_rt=0.0020,
        deadband=0.03,
        train_mode=True,
        device=device,
    )

    actor = SimplexActor(n_assets=n_assets, n_features=n_features, lookback=lookback).to(device)
    critic = QuantileCriticEnsemble(
        n_assets=n_assets,
        n_features=n_features,
        lookback=lookback,
        n_critics=n_critics,
        n_quantiles=n_quantiles,
    ).to(device)
    critic_target = copy.deepcopy(critic).to(device)
    for p in critic_target.parameters():
        p.requires_grad_(False)

    actor_opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)

    target_entropy = -float(n_assets)  # -3.0
    log_alpha = torch.tensor(math.log(0.1), device=device, dtype=torch.float32, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)

    taus = (torch.arange(n_quantiles, device=device, dtype=torch.float32) + 0.5) / n_quantiles
    replay = GPURingReplayBuffer(
        capacity=buffer_capacity,
        port_dim=n_assets + 5,
        act_dim=n_assets + 1,
        device=device,
    )

    use_amp = device.type == "cuda"
    ckpt_path = out_dir / f"best_fold{fold.fold_id}_seed{seed}.pt"
    progress_path = out_dir / "progress.jsonl"

    obs_win, obs_port = env.reset_all()
    steps_done = 0
    next_eval = eval_every
    best_score = -1e9
    best_val_metrics: dict[str, float] = {}

    t0 = time.perf_counter()
    pbar = tqdm(
        total=total_steps,
        desc=f"Fold {fold.fold_id} ({fold.name}) Seed {seed}",
        unit="step",
        dynamic_ncols=True,
    )

    last_c_loss = 0.0
    last_a_loss = 0.0

    while steps_done < total_steps:
        actor.eval()
        with torch.no_grad():
            if steps_done < warmup_steps:
                raw_logits = torch.randn((num_envs, n_assets), device=device) * 1.5
                logits = torch.cat([torch.zeros((num_envs, 1), device=device), raw_logits], dim=-1)
                action = F.softmax(logits, dim=-1)
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    action, _ = actor(obs_win, obs_port, deterministic=False)

        next_win, next_port, reward, _, info = env.step(action)
        replay.add_batch(
            curr_t=info["curr_t_idx"],
            curr_port=info["curr_port_state"],
            action=action.float(),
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
                        next_act, next_logp = actor(b_nwin, b_nport, deterministic=False)
                        next_q_all = critic_target(b_nwin, b_nport, next_act)  # [B, M, K]
                    # Usar mezcla de los 2 críticos más conservadores por muestra en sus cuantiles
                    q_sorted, _ = torch.sort(next_q_all.float(), dim=-1)
                    q_means = q_sorted.mean(dim=-1)  # [B, M]
                    _, worst_idx = torch.topk(q_means, k=min(2, n_critics), dim=-1, largest=False)
                    gather_idx = worst_idx.unsqueeze(-1).expand(-1, -1, n_quantiles)
                    next_q_min = torch.gather(q_sorted, 1, gather_idx).mean(dim=1)  # [B, K]

                    alpha = log_alpha.exp().detach()
                    target_q = b_rew.unsqueeze(-1) + (1.0 - b_done.unsqueeze(-1)) * gamma * (
                        next_q_min - alpha * next_logp.unsqueeze(-1)
                    )

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    enc_c = critic.encode(b_cwin, b_cport)
                    pred_q = critic.forward_from_enc(enc_c, b_act)
                c_loss = quantile_huber_loss(pred_q, target_q, taus, kappa=1.0)
                if not torch.isfinite(c_loss):
                    raise RuntimeError("Non-finite loss detected in critic")

                critic_opt.zero_grad(set_to_none=True)
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()
                last_c_loss = float(c_loss.item())

                # Update Actor + Alpha (reutilizando enc_c.detach() para ahorrar una pasada de TCN+MHA)
                for p in critic.parameters():
                    p.requires_grad_(False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pi_act, pi_logp = actor(b_cwin, b_cport, deterministic=False)
                    q_pi = critic.forward_from_enc(enc_c.detach(), pi_act)
                q_cvar = compute_risk_averse_q(q_pi, cvar_alpha=0.20, mean_weight=0.60)
                alpha_cur = log_alpha.exp().detach()
                a_loss = (alpha_cur * pi_logp - q_cvar).mean()
                if not torch.isfinite(a_loss):
                    raise RuntimeError("Non-finite loss detected in actor")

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
                    log_alpha.clamp_(math.log(1e-4), math.log(2.0))

                # Polyak update critic_target
                with torch.no_grad():
                    for pt, p in zip(critic_target.parameters(), critic.parameters()):
                        pt.data.mul_(1.0 - tau_polyak).add_(p.data, alpha=tau_polyak)

        # Evaluación periódica en Validación (nunca toca Test)
        if steps_done >= next_eval or steps_done >= total_steps:
            actor.eval()
            val_res = run_deterministic_eval(
                actor_fn=lambda w, p: actor.act_deterministic(w, p),
                features=feat_val,
                exec_ret=ret_val,
                exec_fund=fund_val,
                start_idx=fold.val_start_idx,
                end_idx=fold.val_end_idx,
                c_rt=0.0020,
                lag_bars=0,
                deadband=0.03,
                lookback=lookback,
            )
            score = _val_composite_score(val_res.sharpe_annualized, val_res.max_drawdown_pct)
            elapsed = max(time.perf_counter() - t0, 1e-6)
            sps = steps_done / elapsed

            if score > best_score or not ckpt_path.exists():
                best_score = score
                best_val_metrics = {
                    "val_return": val_res.total_return,
                    "val_sharpe": val_res.sharpe_annualized,
                    "val_max_dd": val_res.max_drawdown_pct,
                    "val_calmar": val_res.calmar_ratio,
                    "val_rebalances": float(val_res.total_trades_rebalances),
                    "val_score": score,
                }
                torch.save(
                    {
                        "fold_id": fold.fold_id,
                        "fold_name": fold.name,
                        "seed": seed,
                        "steps_done": steps_done,
                        "actor_state_dict": actor.state_dict(),
                        "scaler_median": scaler_med,
                        "scaler_iqr": scaler_iqr,
                        "val_metrics": best_val_metrics,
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
                "val_ret": round(val_res.total_return, 4),
                "val_sr": round(val_res.sharpe_annualized, 4),
                "val_dd": round(val_res.max_drawdown_pct, 4),
                "val_score": round(score, 4),
                "best_score": round(best_score, 4),
            }
            with progress_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"[Fold {fold.fold_id} Seed {seed}] step={steps_done}/{total_steps} "
                f"sps={sps:,.0f} alpha={rec['alpha']:.4f} c_loss={rec['c_loss']:.3f} "
                f"val_ret={val_res.total_return*100:+.1f}% val_SR={val_res.sharpe_annualized:+.2f} "
                f"val_DD={val_res.max_drawdown_pct*100:.1f}% best={best_score:+.2f}",
                flush=True,
            )
            next_eval += eval_every

    pbar.close()
    return ckpt_path


def _summarize_curve(bar_returns: np.ndarray, total_rebalances: int = 0) -> dict[str, float]:
    r = np.asarray(bar_returns, dtype=np.float64)
    eq = np.cumprod(1.0 + r)
    eq_full = np.concatenate([[1.0], eq])
    total_ret = float(eq_full[-1] - 1.0)
    std = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sr = float((np.mean(r) / std) * math.sqrt(2190.0)) if std > 1e-12 else 0.0
    peaks = np.maximum.accumulate(eq_full)
    max_dd = float(np.max(1.0 - eq_full / np.maximum(peaks, 1e-12)))
    years = max(len(r) / 2190.0, 1e-6)
    cagr = (eq_full[-1]) ** (1.0 / years) - 1.0 if eq_full[-1] > 0 else -1.0
    calmar = float(cagr / max_dd) if max_dd > 1e-6 else 0.0
    return {
        "total_return_pct": round(total_ret * 100.0, 2),
        "sharpe_annualized": round(sr, 4),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar_ratio": round(calmar, 4),
        "n_bars_4h": int(len(r)),
        "total_rebalances": int(total_rebalances),
    }


@torch.no_grad()
def evaluate_stitched_oos(
    folds: list[FoldSpec],
    raw_features: np.ndarray,
    exec_ret: np.ndarray,
    exec_fund: np.ndarray,
    timestamps_ms: np.ndarray,
    ckpt_map: dict[int, list[Path]],
    device: torch.device,
    lookback: int = 24,
) -> dict[str, Any]:
    """Evalúa el ensamble multi-seed por fold en Test OOS estricto y concatena 2024-2026."""
    n_assets = raw_features.shape[1]
    n_features = raw_features.shape[2]

    scenarios = {
        "qrsac_20bps": {"c_rt": 0.0020, "lag": 0},
        "qrsac_40bps_2x": {"c_rt": 0.0040, "lag": 0},
        "qrsac_lag1_4h": {"c_rt": 0.0020, "lag": 1},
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

        # Cargar ensamble de actores para este fold junto con su scaler guardado de Train
        actors: list[SimplexActor] = []
        med_ref = None
        iqr_ref = None
        for p in paths:
            ckpt = torch.load(p, map_location=device, weights_only=False)
            actor = SimplexActor(n_assets=n_assets, n_features=n_features, lookback=lookback).to(device)
            actor.load_state_dict(ckpt["actor_state_dict"])
            actor.eval()
            actors.append(actor)
            if med_ref is None:
                med_ref = ckpt["scaler_median"]
                iqr_ref = ckpt["scaler_iqr"]

        norm_f = (raw_features.astype(np.float64) - med_ref.reshape(1, 1, -1)) / np.maximum(
            iqr_ref.reshape(1, 1, -1), 1e-4
        )
        norm_f = np.clip(np.nan_to_num(norm_f, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0).astype(np.float32)

        feat_t = torch.tensor(norm_f[: fold.test_end_idx], device=device, dtype=torch.float32)
        ret_t = torch.tensor(exec_ret[: fold.test_end_idx], device=device, dtype=torch.float32)
        fund_t = torch.tensor(exec_fund[: fold.test_end_idx], device=device, dtype=torch.float32)

        def ensemble_fn(win: torch.Tensor, port: torch.Tensor, _actors: list[SimplexActor] = actors) -> torch.Tensor:
            ws = [a.act_deterministic(win, port) for a in _actors]
            return torch.stack(ws, dim=0).mean(dim=0)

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
            res = run_deterministic_eval(
                actor_fn=ensemble_fn,
                features=feat_t,
                exec_ret=ret_t,
                exec_fund=fund_t,
                start_idx=fold.test_start_idx,
                end_idx=fold.test_end_idx,
                c_rt=sc_cfg["c_rt"],
                lag_bars=sc_cfg["lag"],
                deadband=0.03,
                lookback=lookback,
            )
            stitched_rets[sc_name].append(res.bar_returns)
            stitched_rebal[sc_name] += res.total_trades_rebalances
            f_rep[sc_name] = _summarize_curve(res.bar_returns, res.total_trades_rebalances)
            if sc_name == "qrsac_20bps":
                avg_w = np.mean(res.weights_history, axis=0) if len(res.weights_history) else np.zeros(n_assets + 1)
                f_rep["avg_weights_cash_btc_eth_sol"] = [round(float(x), 4) for x in avg_w]

        # Buy & Hold EW en el mismo tramo exacto con el mismo simulador
        ew_vec = torch.tensor([[0.0, 1.0 / n_assets, 1.0 / n_assets, 1.0 / n_assets]], device=device, dtype=torch.float32)
        bh_res = run_deterministic_eval(
            actor_fn=lambda w, p, _ew=ew_vec: _ew.expand(w.shape[0], -1),
            features=feat_t,
            exec_ret=ret_t,
            exec_fund=fund_t,
            start_idx=fold.test_start_idx,
            end_idx=fold.test_end_idx,
            c_rt=0.0020,
            lag_bars=0,
            deadband=0.03,
            lookback=lookback,
        )
        bh_rets.append(bh_res.bar_returns)
        f_rep["buy_and_hold_ew"] = _summarize_curve(bh_res.bar_returns, bh_res.total_trades_rebalances)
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

    summary["reference_supervised_rotational_top2"] = {
        "total_return_pct": 283.3,
        "sharpe_annualized": 0.98,
        "max_drawdown_pct": 38.7,
        "stress_40bps_return_pct": 109.0,
        "stress_40bps_sharpe": 0.64,
    }
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="THERMOS Phase 1A QR-SAC Walk-Forward GPU Trainer")
    p.add_argument("--data", type=str, default="data/processed/panel_4h_tensors_2021_2026.npz")
    p.add_argument("--out-dir", type=str, default="artifacts/qrsac_4h_run1")
    p.add_argument("--total-steps", type=int, default=1_500_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-capacity", type=int, default=300_000)
    p.add_argument("--updates-per-rollout", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--warmup-steps", type=int, default=10_000)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.smoke_test:
        args.total_steps = 2048
        args.num_envs = 8
        args.batch_size = 32
        args.buffer_capacity = 4096
        args.updates_per_rollout = 2
        args.eval_every = 1024
        args.warmup_steps = 64
        args.seeds = [0]
        args.folds = [3]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(args.data)
    timestamps_ms = npz["timestamps_ms"]
    raw_features = npz["features"]
    exec_ret = npz["exec_ret"]
    exec_fund = npz["exec_fund"]

    all_folds = build_walkforward_folds(timestamps_ms, purge_bars=18, lookback=24)
    selected_folds = [f for f in all_folds if f.fold_id in args.folds]
    if not selected_folds and args.smoke_test:
        selected_folds = [all_folds[-1]]

    print(
        f"=== THERMOS QR-SAC/CVaR-SAC | device={device} | folds={[f.fold_id for f in selected_folds]} "
        f"| seeds={args.seeds} | steps/run={args.total_steps:,} | num_envs={args.num_envs} ===",
        flush=True,
    )

    ckpt_map: dict[int, list[Path]] = {}
    for fold in selected_folds:
        norm_features, med, iqr = fit_robust_scaler_train_only(raw_features, fold.train_end_idx)
        ckpt_map[fold.fold_id] = []
        for seed in args.seeds:
            ckpt = train_single_seed_fold(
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
                batch_size=args.batch_size,
                buffer_capacity=args.buffer_capacity,
                updates_per_rollout=args.updates_per_rollout,
                eval_every=args.eval_every,
                warmup_steps=args.warmup_steps,
            )
            ckpt_map[fold.fold_id].append(ckpt)

    summary = evaluate_stitched_oos(
        folds=selected_folds,
        raw_features=raw_features,
        exec_ret=exec_ret,
        exec_fund=exec_fund,
        timestamps_ms=timestamps_ms,
        ckpt_map=ckpt_map,
        device=device,
    )
    summary_path = out_dir / "oos_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AUDITORIA OOS FINAL ===", flush=True)
    print(json.dumps(summary["stitched_oos"], indent=2), flush=True)


if __name__ == "__main__":
    main()
