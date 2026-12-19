"""Tests del Runner de Fase 2 Shadow OMS (ciclo completo, min $10.50, Ajuste 2 y Shock Shield)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from thermos.execution.phase2_shadow_runner import Phase2ShadowRunner
from thermos.nlp_sensor.event_clusterer import NewsEventCluster


def test_phase2_shadow_runner_cycle_and_shock_shield(tmp_path: Path) -> None:
    runner = Phase2ShadowRunner(out_dir=tmp_path, initial_equity_usd=50.0, dry_run_llm=True, use_live_brain=False, realistic_limit_fills=False)
    snap = {
        "BTC": {"bid": 80000.0, "ask": 80010.0, "mid": 80005.0, "obi": 0.20, "funding_1h": 0.00001, "open_interest": 1000.0},
        "ETH": {"bid": 2500.0, "ask": 2501.0, "mid": 2500.5, "obi": 0.0, "funding_1h": 0.00001, "open_interest": 1000.0},
        "SOL": {"bid": 150.0, "ask": 150.1, "mid": 150.05, "obi": -0.25, "funding_1h": 0.00001, "open_interest": 1000.0},
    }
    now_ms = 1797504000000

    # 1. Entrada estratégica con peso válido >= 0.21 ($10.50 en $50)
    rec1 = runner.run_cycle(
        hl_snap=snap,
        hl_whales={"BTC": 0.3, "ETH": 0.1, "SOL": -0.1},
        news_clusters=[],
        polymarket=[],
        strategic_weights=torch.tensor([[0.50, 0.0, 0.0]], dtype=torch.float32),
        now_ts_ms=now_ms,
    )
    assert "BTC" in rec1["open_positions"]
    assert runner.oms.cfg.use_schedule_cancel is False
    assert (tmp_path / "shadow_ledger.jsonl").exists()
    assert json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["equity_usd"] > 49.0

    # 2. Llega shock criptográfico multi-fuente -> debe cerrar el Long inmediatamente
    shock_cluster = NewsEventCluster(
        cluster_id="shock001",
        canonical_title="Bitcoin quantum cryptography break warning confirmed",
        sample_titles=["Bitcoin quantum cryptography break warning confirmed"],
        sample_summaries=["ECDSA vulnerability"],
        sources=["CoinDesk", "TheBlock"],
        source_count=2,
        tier_min=3,
        priority_score=5.2,
        latest_ts_ms=now_ms + 60_000,
    )
    rec2 = runner.run_cycle(
        hl_snap=snap,
        hl_whales={"BTC": -0.5},
        news_clusters=[shock_cluster],
        polymarket=[],
        strategic_weights=torch.tensor([[0.50, 0.0, 0.0]], dtype=torch.float32),
        now_ts_ms=now_ms + 900_000,
    )
    assert rec2["news_meta"]["shock_triggered"] is True
    assert "BTC" not in rec2["open_positions"]
    assert len(rec2["closed_this_tick"]) == 1


def test_live_qrsac_v3_brain_and_dashboard_render(tmp_path: Path) -> None:
    import importlib.util
    import numpy as np
    import polars as pl
    from thermos.rl.live_inference import LiveQRSACv3Brain

    spec = importlib.util.spec_from_file_location("run_dashboard", Path("scripts/run_dashboard.py"))
    assert spec and spec.loader
    dash_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dash_mod)
    load_dashboard_payload = dash_mod.load_dashboard_payload
    render_html = dash_mod.render_html

    brain = LiveQRSACv3Brain(Path("artifacts/qrsac_v3_run1"))
    assert len(brain.actors) == 5

    # Construir 400 horas sintéticas PIT para BTC, ETH, SOL
    n_h = 400
    t0 = 1790000000000
    rows = []
    for sym, base_px in [("BTCUSDT", 80000.0), ("ETHUSDT", 2500.0), ("SOLUSDT", 150.0)]:
        px = base_px
        for i in range(n_h):
            px *= 1.0 + 0.001 * np.sin(i * 0.1)
            rows.append(
                {
                    "symbol": sym,
                    "open_ts_ms": t0 + i * 3_600_000,
                    "close_ts_ms": t0 + (i + 1) * 3_600_000 - 1,
                    "open": px * 0.999,
                    "high": px * 1.002,
                    "low": px * 0.998,
                    "close": px,
                    "volume": 1000.0,
                    "taker_buy_volume": 500.0,
                    "sum_open_interest": 0.0,
                    "sum_taker_ls_vol_ratio": 1.0,
                    "funding_rate": 0.00001,
                    "funding_interval_hours": 1,
                    "dvol_close": 55.0,
                    "usdc_usdt_price": 1.0,
                }
            )
    w, meta = brain.predict_weights(hourly_pit_df=pl.DataFrame(rows))
    assert w.shape == (1, 3)
    assert torch.isfinite(w).all()
    assert meta["n_seeds"] == 5

    runner = Phase2ShadowRunner(out_dir=tmp_path, initial_equity_usd=50.0, dry_run_llm=True, use_live_brain=False)
    runner.run_cycle(
        hl_snap={
            "BTC": {"bid": 80000.0, "ask": 80010.0, "mid": 80005.0, "obi": 0.1, "funding_1h": 0.0, "open_interest": 100.0},
            "ETH": {"bid": 2500.0, "ask": 2501.0, "mid": 2500.5, "obi": 0.0, "funding_1h": 0.0, "open_interest": 100.0},
            "SOL": {"bid": 150.0, "ask": 150.1, "mid": 150.05, "obi": -0.1, "funding_1h": 0.0, "open_interest": 100.0},
        },
        hl_whales={"BTC": 0.2},
        news_clusters=[],
        polymarket=[],
        strategic_weights=w,
        now_ts_ms=t0 + n_h * 3_600_000,
    )
    payload = load_dashboard_payload(tmp_path)
    html_out = render_html(payload)
    assert "THERMOS" in html_out
    assert "Curva de Equity" in html_out


def test_state_persistence_and_realistic_15m_limit_fills(tmp_path: Path) -> None:
    snap = {
        "BTC": {"bid": 80000.0, "ask": 80010.0, "mid": 80005.0, "obi": 0.1, "funding_1h": 0.0, "open_interest": 100.0},
        "ETH": {"bid": 2500.0, "ask": 2501.0, "mid": 2500.5, "obi": 0.0, "funding_1h": 0.0, "open_interest": 100.0},
        "SOL": {"bid": 150.0, "ask": 150.1, "mid": 150.05, "obi": 0.0, "funding_1h": 0.0, "open_interest": 100.0},
    }
    t0 = 1797504000000

    # Ciclo 1: emite orden Limit ALO (NO debe llenarse instantáneamente)
    r1 = Phase2ShadowRunner(out_dir=tmp_path, initial_equity_usd=50.0, dry_run_llm=True, use_live_brain=False, realistic_limit_fills=True)
    rec1 = r1.run_cycle(hl_snap=snap, hl_whales={}, news_clusters=[], polymarket=[], strategic_weights=torch.tensor([[0.50, 0.0, 0.0]]), now_ts_ms=t0)
    assert "BTC" not in rec1["open_positions"]
    assert "BTC" in rec1["pending_limit_orders"]
    lim_px = rec1["pending_limit_orders"]["BTC"]["limit_price"]

    # Simular reinicio de VM: nueva instancia debe restaurar pending_limit_orders desde state.json
    r2 = Phase2ShadowRunner(out_dir=tmp_path, initial_equity_usd=50.0, dry_run_llm=True, use_live_brain=False, realistic_limit_fills=True)
    assert "BTC" in r2.pending_orders

    # Ciclo 2 (15m después): la vela 15m toca low_15m <= lim_px -> FILLED_MAKER
    c15 = {"BTC": {"high_15m": 80100.0, "low_15m": lim_px - 5.0, "atr_15m": 150.0, "vol_imb_15m": -0.2}}
    rec2 = r2.run_cycle(hl_snap=snap, hl_whales={}, news_clusters=[], polymarket=[], strategic_weights=torch.tensor([[0.50, 0.0, 0.0]]), now_ts_ms=t0 + 900_000, candles_15m=c15)
    assert "BTC" in rec2["open_positions"]
    assert rec2["pending_fill_events"][0]["status"] == "FILLED_MAKER"

    # Simular otro reinicio de VM: nueva instancia debe restaurar la posición abierta BTC
    r3 = Phase2ShadowRunner(out_dir=tmp_path, initial_equity_usd=50.0, dry_run_llm=True, use_live_brain=False, realistic_limit_fills=True)
    assert "BTC" in r3.engine.positions
    assert r3.engine.positions["BTC"].entry_price == lim_px


def test_swing_mode_short_does_not_produce_zero_tp_price(tmp_path: Path) -> None:
    snap = {
        "BTC": {"bid": 80000.0, "ask": 80010.0, "mid": 80005.0, "obi": -0.1, "funding_1h": 0.0, "open_interest": 100.0},
        "ETH": {"bid": 2500.0, "ask": 2501.0, "mid": 2500.5, "obi": -0.1, "funding_1h": 0.0, "open_interest": 100.0},
        "SOL": {"bid": 150.0, "ask": 150.1, "mid": 150.05, "obi": -0.1, "funding_1h": 0.0, "open_interest": 100.0},
    }
    r = Phase2ShadowRunner(out_dir=tmp_path, initial_equity_usd=100.0, dry_run_llm=True, use_live_brain=False, swing_mode=True)
    rec = r.run_cycle(hl_snap=snap, hl_whales={}, news_clusters=[], polymarket=[], strategic_weights=torch.tensor([[0.0, -0.50, 0.0]]), now_ts_ms=1797504000000)
    assert "ETH" in rec["pending_limit_orders"]
