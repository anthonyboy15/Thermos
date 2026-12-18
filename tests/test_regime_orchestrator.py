"""Tests del Orquestador Multi-Régimen S01 (BULL + BEAR estructural + RANGE Defensa)."""

from __future__ import annotations

import numpy as np

from thermos.strategies.regime_orchestrator import (
    blend_multi_regime_weights,
    compute_bear_specialist_weights_np,
    compute_regime_probabilities_np,
)


def test_regime_probabilities_and_bear_specialist_gating() -> None:
    # 1. Bull claro
    reg_bull = compute_regime_probabilities_np(btc_dist_sma120=0.10, btc_dist_sma300=0.20, btc_adx_norm=0.35)
    assert reg_bull.label == "BULL"
    assert reg_bull.p_bear == 0.0
    assert abs(reg_bull.p_bull + reg_bull.p_range + reg_bull.p_bear - 1.0) < 1e-3

    # 2. Bear estructural confirmado (AMBAS debajo de -2% y -1%)
    reg_bear = compute_regime_probabilities_np(btc_dist_sma120=-0.10, btc_dist_sma300=-0.20, btc_adx_norm=0.35)
    assert reg_bear.label == "BEAR"
    assert reg_bear.p_bear > 0.50

    w_bear_on = compute_bear_specialist_weights_np(
        dist_sma120=np.array([-0.10, -0.12, -0.15]),
        dist_sma300=np.array([-0.20, -0.22, -0.25]),
        ret_18b=np.array([-0.05, -0.06, -0.07]),
        ret_42b=np.array([-0.10, -0.12, -0.14]),
        vwap_dist_6b=np.array([0.01, 0.01, 0.01]),
        rsi_norm_30b=np.array([0.52, 0.55, 0.50]),
        z_funding_180b=np.array([0.2, 0.1, 0.0]),
        obv_roc_20b=np.array([-0.5, -0.6, -0.4]),
        btc_dist_sma120=-0.10,
        btc_dist_sma300=-0.20,
        fng_value=30.0,
    )
    assert np.all(w_bear_on < 0.0)

    # 3. Dip leve dentro de mercado alcista -> BEAR debe permanecer en 0.0
    w_bear_dip = compute_bear_specialist_weights_np(
        dist_sma120=np.array([-0.01, -0.01, -0.01]),
        dist_sma300=np.array([0.08, 0.08, 0.08]),
        ret_18b=np.array([-0.05, -0.06, -0.07]),
        ret_42b=np.array([-0.10, -0.12, -0.14]),
        vwap_dist_6b=np.array([0.0, 0.0, 0.0]),
        rsi_norm_30b=np.array([0.5, 0.5, 0.5]),
        z_funding_180b=np.array([0.0, 0.0, 0.0]),
        obv_roc_20b=np.array([-0.5, -0.5, -0.5]),
        btc_dist_sma120=-0.01,
        btc_dist_sma300=0.08,
        fng_value=45.0,
    )
    assert np.all(w_bear_dip == 0.0)

    # 4. Capitulación extrema (FnG <= 15) -> BEAR bloqueado
    w_bear_cap = compute_bear_specialist_weights_np(
        dist_sma120=np.array([-0.10, -0.12, -0.15]),
        dist_sma300=np.array([-0.20, -0.22, -0.25]),
        ret_18b=np.array([-0.05, -0.06, -0.07]),
        ret_42b=np.array([-0.10, -0.12, -0.14]),
        vwap_dist_6b=np.array([0.0, 0.0, 0.0]),
        rsi_norm_30b=np.array([0.5, 0.5, 0.5]),
        z_funding_180b=np.array([0.0, 0.0, 0.0]),
        obv_roc_20b=np.array([-0.5, -0.5, -0.5]),
        btc_dist_sma120=-0.10,
        btc_dist_sma300=-0.20,
        fng_value=10.0,
    )
    assert np.all(w_bear_cap == 0.0)

    # 5. Blend neto respeta límites
    w_net, meta = blend_multi_regime_weights(
        np.array([0.5, 0.5, 0.5]),
        np.array([0.0, 0.0, 0.0]),
        w_bear_on,
        reg_bear,
    )
    assert w_net.shape == (3,)
    assert meta["regime_label"] == "BEAR"
