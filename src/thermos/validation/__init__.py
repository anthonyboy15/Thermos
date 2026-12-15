"""Validación Walk-Forward, simulación 100% Taker + funding horario y auditoría DSR/PBO."""

from thermos.validation.backtest_sim import BacktestResult, SimulatedTrade, run_causal_backtest
from thermos.validation.stats_audit import (
    append_trial_ledger,
    compute_cscv_pbo,
    compute_deflated_sharpe_ratio,
    purged_walk_forward_splits,
    stationary_bootstrap_ablation_pvalue,
)

__all__ = [
    "BacktestResult",
    "SimulatedTrade",
    "append_trial_ledger",
    "compute_cscv_pbo",
    "compute_deflated_sharpe_ratio",
    "purged_walk_forward_splits",
    "run_causal_backtest",
    "stationary_bootstrap_ablation_pvalue",
]
