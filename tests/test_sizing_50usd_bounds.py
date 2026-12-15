"""Tests de dimensionamiento en $50 USDC incluyendo caso obligatorio DVOL > p90 (Ajuste 1)."""

from __future__ import annotations

import pytest

from thermos.risk.sizing import RiskSizingConfig, compute_position_size
from thermos.signals.engine_s1 import S1LongParams, evaluate_s1_long
from thermos.signals.gates import GateSnapshot


def test_sizing_within_50usd_to_killswitch_floor() -> None:
    cfg = RiskSizingConfig()
    # Desde $50.00 hasta $37.50 Kill-Switch con SL entre 2.0% y 4.5% nunca cae debajo de $10.50 en ETH
    for eq in (50.0, 42.0, 37.50):
        for sl in (0.020, 0.030, 0.045):
            res = compute_position_size(
                equity_usd=eq,
                mark_price=2500.0,
                stop_loss_pct=sl,
                sz_decimals=4,
                dvol_high_regime=False,
                cfg=cfg,
            )
            assert res.approved is True, f"Falló en eq={eq}, sl={sl}: {res}"
            assert res.notional_usd >= 10.50
            assert res.risk_usd <= eq * 0.015 + 1e-9
            assert res.effective_leverage <= 1.00 + 1e-9


def test_ajuste1_dvol_gt_p90_does_not_halve_risk_or_break_min_notional() -> None:
    """Caso específico obligatorio (Ajuste 1): DVOL > p90 NO aplica 0.5*r; endurece señal y salta < $10.50."""
    cfg = RiskSizingConfig()

    # 1) En $50 con SL=4.5% y DVOL>p90, antes habría dado $50*0.0075/0.045 = $8.33 (<$10)!
    # Con Ajuste 1, mantiene r=1.5% => $16.67 >= $10.50 (aprobado sin violar min_notional)
    res_high_dvol = compute_position_size(
        equity_usd=50.0,
        mark_price=2500.0,
        stop_loss_pct=0.045,
        sz_decimals=4,
        dvol_high_regime=True,
        cfg=cfg,
    )
    assert res_high_dvol.approved is True
    assert res_high_dvol.notional_usd == pytest.approx(16.5, abs=0.3)
    assert res_high_dvol.notional_usd >= 10.50

    # 2) Si por redondeo o equity menor el nocional cuantizado cae por debajo de $10.50 -> SKIP_TRADE
    res_skip = compute_position_size(
        equity_usd=37.50,
        mark_price=90000.0,
        stop_loss_pct=0.045,
        sz_decimals=5,  # BTC step = 0.00001 ($0.90). raw = $12.50 -> 0.00013 BTC = $11.70; con price=$110k y SL=4.5% -> 0.00011=$12.1; probemos price=$60k step=$0.6 -> probemos cfg estricto:
        dvol_high_regime=True,
        cfg=RiskSizingConfig(safe_min_notional_usd=10.50, risk_per_trade_pct=0.010, min_equity_floor_usd=30.0),
    )
    # Con equity=37.50, r=1%, SL=4.5% -> raw=$8.33 < $10.50 => debe omitirse limpiamente
    assert res_skip.approved is False
    assert res_skip.reason == "BELOW_SAFE_MIN_NOTIONAL"

    # 3) Verificar que DVOL > p90 endurece el umbral de señal en engine_s1.py
    gates = GateSnapshot()
    params = S1LongParams(oi_drop_z_thresh=-2.2, funding_z_thresh=-1.5, taker_ratio_recover_z_thresh=-0.5)
    sig_normal = evaluate_s1_long(
        z_delta_oi=-2.35,
        z_funding=-1.60,
        z_taker_ratio=-0.20,
        absorption_long_ok=True,
        atr_pct=0.025,
        dvol_high_regime=False,
        gates=gates,
        params=params,
    )
    sig_dvol_high = evaluate_s1_long(
        z_delta_oi=-2.35,
        z_funding=-1.60,
        z_taker_ratio=-0.20,
        absorption_long_ok=True,
        atr_pct=0.025,
        dvol_high_regime=True,
        gates=gates,
        params=params,
    )
    assert sig_normal.direction == 1
    assert sig_dvol_high.direction == 0  # Rechazado porque -2.35 > -2.70 (endurecido +0.50)


def test_kill_switch_floor_blocks_sizing_below_37_50() -> None:
    res = compute_position_size(equity_usd=37.40, mark_price=2500.0, stop_loss_pct=0.03, sz_decimals=4)
    assert res.approved is False
    assert res.reason == "ACCOUNT_KILL_SWITCH_FLOOR"
