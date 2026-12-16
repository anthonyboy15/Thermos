"""Módulo de Deep Reinforcement Learning en GPU (QR-SAC / CVaR-SAC) para THERMOS."""

from thermos.rl.gpu_portfolio_env import GPUPortfolioEnv, run_deterministic_eval
from thermos.rl.qrsac_network import (
    GPURingReplayBuffer,
    MarketAttentionEncoder,
    QuantileCriticEnsemble,
    SimplexActor,
    quantile_huber_loss,
)

__all__ = [
    "GPUPortfolioEnv",
    "GPURingReplayBuffer",
    "MarketAttentionEncoder",
    "QuantileCriticEnsemble",
    "SimplexActor",
    "quantile_huber_loss",
    "run_deterministic_eval",
]
