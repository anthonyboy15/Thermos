"""Tests del calibrador táctico L2 + Volume Imbalance sobre Hyperliquid l2Book y aggTrades."""

from __future__ import annotations

from thermos.execution.l2_tactical_calibrator import (
    compute_l2_orderbook_imbalance,
    select_calibrated_maker_offset_bps,
)


def test_compute_l2_orderbook_imbalance_bounds() -> None:
    levels = [
        [{"px": "100.0", "sz": "30.0"}, {"px": "99.9", "sz": "20.0"}],
        [{"px": "100.1", "sz": "10.0"}, {"px": "100.2", "sz": "10.0"}],
    ]
    obi = compute_l2_orderbook_imbalance(levels, depth=5)
    assert 0.40 < obi < 0.50
    assert compute_l2_orderbook_imbalance([], depth=5) == 0.0


def test_select_calibrated_maker_offset_bps_regimes() -> None:
    # Compra con flujo comprador fuerte (breakout) -> 5 bps para no perder el tren
    assert select_calibrated_maker_offset_bps(is_buy=True, volume_imbalance=0.30, l2_obi=0.20) == 5.0
    # Compra con flujo neutral -> 10 bps
    assert select_calibrated_maker_offset_bps(is_buy=True, volume_imbalance=0.0, l2_obi=0.0) == 10.0
    # Compra con flujo vendedor (pullback hacia nuestro bid) -> 18 bps descuento
    assert select_calibrated_maker_offset_bps(is_buy=True, volume_imbalance=-0.25, l2_obi=-0.20) == 18.0
    # Venta con flujo comprador (pullback hacia nuestro ask) -> 18 bps descuento
    assert select_calibrated_maker_offset_bps(is_buy=False, volume_imbalance=0.25, l2_obi=0.20) == 18.0
