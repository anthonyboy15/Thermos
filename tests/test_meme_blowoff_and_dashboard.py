"""Tests de Estrategia S02 (Altcoins/Memecoins) y Dashboard Multi-Estrategia."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from thermos.execution.meme_shadow_runner import MemeShadowRunner
from thermos.strategies.meme_blowoff import evaluate_meme_pattern_15m, scan_hyperliquid_alt_universe


def _make_candles(prices: list[float], vols: list[float] | None = None, o_shift: float = 0.0) -> list[dict]:
    out = []
    for i, c in enumerate(prices):
        v = vols[i] if vols else 1000.0
        o = c * (1.0 + o_shift)
        hi = max(o, c) * 1.005
        lo = min(o, c) * 0.995
        out.append({"t": 1790000000000 + i * 900_000, "o": o, "h": hi, "l": lo, "c": c, "v": v})
    return out


def test_universe_scanner_and_meme_signals() -> None:
    mock_meta = [
        {
            "universe": [
                {"name": "BTC", "maxLeverage": 50},
                {"name": "PUMP", "maxLeverage": 10},
                {"name": "TINY", "maxLeverage": 3},
            ]
        },
        [
            {"markPx": "45000", "prevDayPx": "40000", "dayNtlVlm": "500000000", "openInterest": "10000", "funding": "0.00001"},
            {"markPx": "1.20", "prevDayPx": "1.00", "dayNtlVlm": "15000000", "openInterest": "5000000", "funding": "0.00002"},
            {"markPx": "0.10", "prevDayPx": "0.05", "dayNtlVlm": "200000", "openInterest": "100000", "funding": "0.0"},
        ],
    ]
    cands = scan_hyperliquid_alt_universe(meta_and_ctxs=mock_meta)
    assert [c.coin for c in cands] == ["PUMP"]

    # Fase A: Breakout Long
    px_break = [1.00] * 100 + [1.12]
    vols_break = [1000.0] * 100 + [3500.0]
    candles_long = _make_candles(px_break, vols_break, o_shift=-0.02)
    sig_long = evaluate_meme_pattern_15m("PUMP", candles_long, funding_1h=0.00002, l2_obi=0.2)
    assert sig_long.phase == "BREAKOUT_LONG"
    assert sig_long.direction == 1

    # Fase B: Blow-Off Short tras pump +35% y rechazo -6.7% bajo EMA20/VWAP4h
    px_pump = [1.00] * 80 + [1.35] * 20 + [1.26]
    candles_short = _make_candles(px_pump, o_shift=0.02)
    sig_short = evaluate_meme_pattern_15m("PUMP", candles_short, funding_1h=0.00001, l2_obi=-0.1)
    assert sig_short.phase == "BLOWOFF_SHORT"
    assert sig_short.direction == -1

    # Escudo Anti-Squeeze cuando funding_1h < -0.0001
    sig_blocked = evaluate_meme_pattern_15m("PUMP", candles_short, funding_1h=-0.0003, l2_obi=-0.1)
    assert sig_blocked.direction == 0
    assert "anti-squeeze" in sig_blocked.reason.lower()


def test_meme_runner_persistence_and_multistrategy_dashboard(tmp_path: Path) -> None:
    px_pump = [1.00] * 80 + [1.35] * 20 + [1.26]
    candles = _make_candles(px_pump, o_shift=0.02)
    snap = {"PUMP": {"bid": 1.259, "ask": 1.261, "mid": 1.26, "obi": -0.1, "funding_1h": 0.00001, "open_interest": 5e6}}

    r1 = MemeShadowRunner(out_dir=tmp_path, initial_equity_usd=50.0, realistic_limit_fills=True)
    rec1 = r1.run_cycle(snap=snap, candles_by_coin={"PUMP": candles}, watchlist=[{"coin": "PUMP", "ret_24h_pct": 26.0}], now_ts_ms=1797504000000)
    assert "PUMP" in rec1["pending_limit_orders"]

    r2 = MemeShadowRunner(out_dir=tmp_path, initial_equity_usd=50.0, realistic_limit_fills=True)
    assert "PUMP" in r2.pending_orders

    # Dashboard multi-estrategia con PAPER y LIVE
    spec = importlib.util.spec_from_file_location("run_dashboard", Path("scripts/run_dashboard.py"))
    assert spec and spec.loader
    dash = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dash)

    strategies = [
        {"id": "core_rl", "name": "S01 — Core RL", "mode": "PAPER", "initial_equity_usd": 50.0, "data_dir": str(tmp_path), "description": "Base"},
        {"id": "meme_blowoff", "name": "S02 — Alt/Meme", "mode": "LIVE", "initial_equity_usd": 50.0, "data_dir": str(tmp_path), "description": "Meme"},
    ]
    html_out = dash.render_html(dash.load_dashboard_payload(tmp_path), strategies=strategies, active_strategy_id="meme_blowoff")
    assert "PAPER · Ficticio" in html_out
    assert "LIVE · Dinero Real" in html_out
    assert "Escáner Alt/Meme" in html_out
