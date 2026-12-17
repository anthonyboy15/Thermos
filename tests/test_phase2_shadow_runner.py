"""Tests del Runner de Fase 2 Shadow OMS (ciclo completo, min $10.50, Ajuste 2 y Shock Shield)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from thermos.execution.phase2_shadow_runner import Phase2ShadowRunner
from thermos.nlp_sensor.event_clusterer import NewsEventCluster


def test_phase2_shadow_runner_cycle_and_shock_shield(tmp_path: Path) -> None:
    runner = Phase2ShadowRunner(out_dir=tmp_path, initial_equity_usd=50.0, dry_run_llm=True)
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
