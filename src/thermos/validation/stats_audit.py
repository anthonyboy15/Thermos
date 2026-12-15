"""Auditoría estadística: DSR (curtosis de Pearson), Purged CV + Embargo, PBO/CSCV y ledger."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329


def compute_deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    periods_per_year: float = 8760.0,
) -> float:
    """Calcula DSR (Bailey & López de Prado, 2014) usando curtosis de Pearson (`fisher=False`)."""
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    if n < 10 or np.std(r, ddof=1) < 1e-12:
        return 0.0

    sr_non_ann = float(np.mean(r) / np.std(r, ddof=1))
    skew = float(stats.skew(r, bias=False))
    # CRÍTICO (Regla Auditoría): fisher=False -> Pearson kurtosis (3.0 para Normal)
    kurt_pearson = float(stats.kurtosis(r, fisher=False, bias=False))

    if n_trials <= 1:
        sr_0 = 0.0
    else:
        years = max(n / periods_per_year, 1e-6)
        sigma_sr = 1.0 / math.sqrt(max(n - 1, 1))
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr_0 = sigma_sr * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)
        _ = years

    denom_sq = 1.0 - skew * sr_non_ann + ((kurt_pearson - 1.0) / 4.0) * (sr_non_ann**2)
    if denom_sq <= 1e-12:
        return 0.0

    z_dsr = ((sr_non_ann - sr_0) * math.sqrt(n - 1)) / math.sqrt(denom_sq)
    return float(stats.norm.cdf(z_dsr))


def purged_walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    purge_bars: int = 48,
    embargo_bars: int = 48,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Genera particiones Walk-Forward/Purged con purga y embargo de solapamiento."""
    fold_size = n_samples // (n_splits + 1)
    if fold_size <= purge_bars + 10:
        raise ValueError("Muestras insuficientes para el tamaño de purga/embargo solicitado")

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, n_splits + 1):
        test_start = k * fold_size
        test_end = min(n_samples, (k + 1) * fold_size)
        train_end = max(0, test_start - purge_bars)
        train_idx = np.arange(0, train_end, dtype=np.int64)
        test_idx = np.arange(test_start, test_end, dtype=np.int64)
        _ = embargo_bars  # En Walk-Forward causal no hay train posterior al test
        if len(train_idx) > 0 and len(test_idx) > 0:
            splits.append((train_idx, test_idx))
    return splits


def compute_cscv_pbo(
    strategy_returns_matrix: np.ndarray,
    n_partitions: int = 8,
) -> float:
    """Estima Probability of Backtest Overfitting (PBO) vía CSCV sobre matriz (T, N_configs)."""
    from itertools import combinations

    t_len, n_configs = strategy_returns_matrix.shape
    if n_configs < 2:
        return 0.0
    if n_partitions % 2 != 0:
        raise ValueError("n_partitions debe ser par")

    blocks = np.array_split(strategy_returns_matrix, n_partitions, axis=0)
    half = n_partitions // 2
    overfit_count = 0
    total_combos = 0

    for is_indices in combinations(range(n_partitions), half):
        oos_indices = [idx for idx in range(n_partitions) if idx not in is_indices]
        is_mat = np.vstack([blocks[i] for i in is_indices])
        oos_mat = np.vstack([blocks[i] for i in oos_indices])

        is_std = np.std(is_mat, axis=0, ddof=1)
        is_sr = np.divide(np.mean(is_mat, axis=0), is_std, out=np.zeros(n_configs), where=is_std > 1e-12)
        best_idx = int(np.argmax(is_sr))

        oos_std = np.std(oos_mat, axis=0, ddof=1)
        oos_sr = np.divide(np.mean(oos_mat, axis=0), oos_std, out=np.zeros(n_configs), where=oos_std > 1e-12)

        rank = stats.rankdata(oos_sr, method="average")[best_idx]
        w_bar = rank / (n_configs + 1.0)
        if w_bar <= 0.5:
            overfit_count += 1
        total_combos += 1

    return float(overfit_count / total_combos) if total_combos > 0 else 1.0


def stationary_bootstrap_ablation_pvalue(
    returns_with_s2: np.ndarray,
    returns_base_s1: np.ndarray,
    n_boot: int = 1000,
    block_len: int = 24,
    seed: int = 42,
) -> float:
    """Test de ablación por block-bootstrap: H0 es Sharpe(S1+S2) <= Sharpe(S1)."""
    diff = np.asarray(returns_with_s2, dtype=np.float64) - np.asarray(returns_base_s1, dtype=np.float64)
    n = len(diff)
    if n < block_len or np.std(diff) < 1e-12:
        return 1.0

    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_len)
    centered = diff - np.mean(diff)
    obs_mean = float(np.mean(diff))
    ge_count = 0

    for _ in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        sample = np.concatenate([centered[s : s + block_len] for s in starts])[:n]
        if float(np.mean(sample)) >= obs_mean:
            ge_count += 1
    return float((ge_count + 1) / (n_boot + 1))


def append_trial_ledger(ledger_path: str | Path, trial_record: dict[str, Any]) -> None:
    """Registra inmutablemente cada ensayo en `artifacts/trials_ledger.jsonl`."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        **trial_record,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
