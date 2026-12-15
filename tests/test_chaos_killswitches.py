"""Tests de caos, kill-switches y bloqueo estricto de scheduleCancel (Ajuste 2)."""

from __future__ import annotations

import pytest

from thermos.execution.hyperliquid_oms import HyperliquidOMS, OMSConfig
from thermos.risk.circuit_breakers import CircuitBreakerMonitor, RiskAccountState
from thermos.signals.gates import GateSnapshot, check_structural_gates


def test_ajuste2_schedule_cancel_is_strictly_forbidden() -> None:
    with pytest.raises(RuntimeError, match="scheduleCancel"):
        OMSConfig(use_schedule_cancel=True)

    oms = HyperliquidOMS(OMSConfig(use_schedule_cancel=False))
    with pytest.raises(RuntimeError, match="scheduleCancel"):
        oms.schedule_cancel(1730419200000)


def test_ajuste2_reconnect_preserves_l1_stop_loss_and_cancels_only_entries() -> None:
    oms = HyperliquidOMS()
    open_orders = [
        {"coin": "ETH", "oid": 101, "reduceOnly": False, "isTrigger": False, "orderType": "Limit"},
        {"coin": "ETH", "oid": 102, "reduceOnly": True, "isTrigger": True, "orderType": "Stop Market"},
        {"coin": "ETH", "oid": 103, "reduceOnly": True, "isTrigger": False, "orderType": "Limit"},
    ]
    to_cancel = oms.filter_orphan_entries_to_cancel(open_orders)
    assert to_cancel == [{"coin": "ETH", "oid": 101}]

    orders, grouping = oms.build_entry_and_sl_orders(
        coin="ETH",
        is_buy=True,
        size=0.01,
        limit_px=2500.0,
        stop_loss_px=2425.0,
        take_profit_px=2665.0,
        tif="Ioc",
    )
    assert grouping == "normalTpsl"
    assert orders[0]["reduce_only"] is False
    assert orders[1]["reduce_only"] is True
    assert orders[1]["order_type"]["trigger"]["tpsl"] == "sl"
    assert orders[1]["order_type"]["trigger"]["isMarket"] is True


def test_circuit_breakers_and_gates() -> None:
    cb = CircuitBreakerMonitor(max_daily_loss_pct=0.03, max_weekly_loss_pct=0.06, account_kill_switch_dd_pct=0.25)
    assert cb.evaluate_sl_ack_latency(1800.0) == "EMERGENCY_FLATTEN"
    assert cb.evaluate_sl_ack_latency(400.0) == "SL_CONFIRMED"

    st_day = RiskAccountState(peak_equity_usd=50.0, day_start_equity_usd=50.0, week_start_equity_usd=50.0, current_equity_usd=48.4)
    ok, reason = cb.check_account(st_day)
    assert ok is False and reason == "DAILY_LOSS_LIMIT_3PCT"

    st_dd = RiskAccountState(peak_equity_usd=50.0, day_start_equity_usd=38.0, week_start_equity_usd=38.0, current_equity_usd=37.5)
    ok_dd, reason_dd = cb.check_account(st_dd)
    assert ok_dd is False and reason_dd == "ACCOUNT_KILL_SWITCH_25PCT" and st_dd.halted_permanently is True

    ok_basis, r_basis = check_structural_gates(GateSnapshot(hl_binance_basis_bps=40.0))
    assert ok_basis is False and r_basis == "BASIS_DIVERGENCE_HIGH"

    ok_peg, r_peg = check_structural_gates(GateSnapshot(usdc_usdt_price=0.991))
    assert ok_peg is False and r_peg == "USDC_DEPEG_GUARD"

    ok_macro, r_macro = check_structural_gates(GateSnapshot(is_macro_blackout=True))
    assert ok_macro is False and r_macro == "MACRO_BLACKOUT"
