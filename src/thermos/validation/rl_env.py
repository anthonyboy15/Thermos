"""Entorno Gymnasium causal para entrenamiento RL (PPO/SAC) sin fuga temporal."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # Permite importar sin gymnasium en runtime local minimalista
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]

_BaseEnv = gym.Env if gym is not None else object


class ThermosDailyTradingEnv(_BaseEnv):
    """Entorno diario causal compatible con Stable-Baselines3 (PPO) y evaluación Walk-Forward.

    - Observación en paso t: vector estandarizado SOLO con estadísticos del bloque `train`
      + posición actual `pos_{t-1}`.
    - Acción discreta: índice en `action_levels` (ej. `[0.0, 0.5, 1.0]` para Long-Flat).
    - Ejecución realista: la acción elegida al cierre del día `t` determina la exposición
      durante el día `t+1` (`ret[t+1]`), cobrando `cost_bps/2` por cambio de posición y
      `daily_funding[t+1]` real.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        features: np.ndarray,
        next_returns: np.ndarray,
        next_funding: np.ndarray,
        dvol_weights: np.ndarray | None = None,
        action_levels: tuple[float, ...] = (0.0, 0.5, 1.0),
        cost_bps: float = 20.0,
        dd_penalty: float = 0.25,
    ) -> None:
        super().__init__()
        self.features = np.asarray(features, dtype=np.float32)
        self.next_returns = np.asarray(next_returns, dtype=np.float64)
        self.next_funding = np.asarray(next_funding, dtype=np.float64)
        self.dvol_weights = (
            np.asarray(dvol_weights, dtype=np.float64)
            if dvol_weights is not None
            else np.ones(len(features), dtype=np.float64)
        )
        self.action_levels = tuple(float(a) for a in action_levels)
        self.half_cost = (cost_bps / 2.0) / 10_000.0
        self.dd_penalty = dd_penalty
        self.n_steps = len(self.features)

        if spaces is not None:
            self.observation_space = spaces.Box(
                low=-10.0,
                high=10.0,
                shape=(self.features.shape[1] + 1,),
                dtype=np.float32,
            )
            self.action_space = spaces.Discrete(len(self.action_levels))

        self._t = 0
        self._pos = 0.0
        self._equity = 1.0
        self._peak = 1.0
        self.bar_returns: list[float] = []

    def _obs(self) -> np.ndarray:
        feat = np.clip(self.features[self._t], -10.0, 10.0)
        return np.append(feat, np.float32(self._pos)).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if gym is not None:
            super().reset(seed=seed)
        self._t = 0
        self._pos = 0.0
        self._equity = 1.0
        self._peak = 1.0
        self.bar_returns = []
        return self._obs(), {}

    def step(self, action: int):
        target_pos = self.action_levels[int(action)] * float(self.dvol_weights[self._t])
        turnover = abs(target_pos - self._pos)
        net_ret = (
            target_pos * float(self.next_returns[self._t])
            - target_pos * float(self.next_funding[self._t])
            - turnover * self.half_cost
        )
        self._pos = target_pos
        self._equity *= max(1e-6, 1.0 + net_ret)
        self._peak = max(self._peak, self._equity)
        dd = (self._peak - self._equity) / self._peak
        self.bar_returns.append(net_ret)

        reward = float(net_ret * 100.0 - self.dd_penalty * dd)
        self._t += 1
        terminated = self._t >= self.n_steps - 1
        obs = self._obs() if not terminated else np.zeros(self.features.shape[1] + 1, dtype=np.float32)
        return obs, reward, terminated, False, {"equity": self._equity, "net_ret": net_ret, "dd": dd}
