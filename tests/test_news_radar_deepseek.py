"""Tests del Radar Emocional Institucional: 50+ fuentes, Event Clustering, DeepSeek 4.1 Flash y Escudo Shock."""

from __future__ import annotations

import torch

from thermos.nlp_sensor.deepseek_radar import (
    DeepSeekNewsRadar,
    apply_news_shock_and_emotion_modulation,
)
from thermos.nlp_sensor.event_clusterer import cluster_news_events
from thermos.nlp_sensor.news_sources import (
    INSTITUTIONAL_NEWS_SOURCES,
    NewsSourceSpec,
    RawNewsItem,
    parse_rss_or_atom_xml,
)


def test_50_plus_institutional_sources_and_rss_parser() -> None:
    assert len(INSTITUTIONAL_NEWS_SOURCES) >= 50
    tiers = {s.tier for s in INSTITUTIONAL_NEWS_SOURCES}
    assert {1, 2, 3, 5}.issubset(tiers)

    rss = """<?xml version="1.0"?><rss><channel>
    <item><title>Bitcoin cryptography breakthrough raises quantum risk</title><link>https://a.com/1</link><description>ECDSA under review</description><pubDate>Thu, 17 Dec 2026 10:00:00 GMT</pubDate></item>
    <item><title>Local celebrity adopts puppy</title><link>https://a.com/2</link><description>Lifestyle</description></item>
    </channel></rss>"""
    spec = NewsSourceSpec("CoinDesk", "https://coindesk.com/rss", 3, 2.5)
    parsed = parse_rss_or_atom_xml(rss, spec)
    assert len(parsed) == 1
    assert "cryptography" in parsed[0].title.lower()


def test_event_clustering_and_shock_shield_modulation() -> None:
    now_ms = 1797504000000
    items = [
        RawNewsItem("1", "CoinDesk", 3, 2.5, "Major Bitcoin quantum cryptography break warning published", "ECDSA risk", "u1", now_ms - 600_000),
        RawNewsItem("2", "TheBlock", 3, 2.5, "Bitcoin quantum cryptography break warning shakes markets", "ECDSA risk", "u2", now_ms - 300_000),
        RawNewsItem("3", "RandomBlog", 5, 1.0, "Bitcoin price prediction 2027", "Noise", "u3", now_ms - 300_000),
    ]
    clusters = cluster_news_events(items)
    assert len(clusters) == 2
    shock_cluster = clusters[0]
    assert shock_cluster.source_count == 2

    radar = DeepSeekNewsRadar(api_key="", max_daily_calls=60)
    assessments = [(c, radar.classify_cluster(c, dry_run=True)) for c in clusters]
    assert assessments[0][1].severity >= 8.0
    assert assessments[0][1].emotion_regime == "STRUCTURAL_FEAR"

    w_in = torch.tensor([[0.8, 0.5, 0.3]], dtype=torch.float32)
    w_out, meta = apply_news_shock_and_emotion_modulation(w_in, assessments, now_ts_ms=now_ms)
    assert meta["shock_triggered"] is True
    assert torch.allclose(w_out, torch.zeros_like(w_in))


def test_gemini_two_tier_cascade_and_rpd_cap(monkeypatch) -> None:
    now_ms = 1797504000000
    items_hi = [
        RawNewsItem("1", "Reuters Business", 1, 3.0, "Fed emergency rate hike shock", "Tightening", "u1", now_ms),
    ]
    items_lo = [
        RawNewsItem("2", "RandomBlog", 5, 1.0, "Weekly market wrap", "Quiet", "u2", now_ms),
    ]
    c_hi = cluster_news_events(items_hi)[0]
    c_lo = cluster_news_events(items_lo)[0]

    calls: list[str] = []

    def fake_call(self, model_name: str, prompt: str) -> dict:
        calls.append(model_name)
        if "emergency" in prompt.lower() or "nivel 1" in prompt.lower():
            return {
                "novelty": 0.9,
                "severity": 8.5,
                "direction_btc": -0.8,
                "direction_eth": -0.8,
                "direction_sol": -0.8,
                "emotion_regime": "STRUCTURAL_FEAR",
                "horizon": "STRUCTURAL",
                "reasoning": "Shock macro confirmado.",
            }
        return {
            "novelty": 0.2,
            "severity": 2.0,
            "direction_btc": 0.0,
            "direction_eth": 0.0,
            "direction_sol": 0.0,
            "emotion_regime": "NOISE",
            "horizon": "INTRADAY",
            "reasoning": "Ruido semanal.",
        }

    monkeypatch.setattr(DeepSeekNewsRadar, "_call_llm_json", fake_call)
    radar = DeepSeekNewsRadar(
        api_key="AIza_fake_test_key",
        provider="gemini",
        max_daily_calls=120,
        max_escalator_calls=1,
    )
    res_lo = radar.classify_cluster(c_lo)
    assert res_lo.model_used == "gemini-3.5-flash-lite"
    assert radar.calls_today == 1
    assert radar.escalator_calls_today == 0

    res_hi = radar.classify_cluster(c_hi)
    assert res_hi.model_used == "gemini-3-flash-preview"
    assert radar.calls_today == 2
    assert radar.escalator_calls_today == 1

    # Segundo evento crítico no debe exceder max_escalator_calls=1
    res_hi2 = radar.classify_cluster(c_hi)
    assert res_hi2.model_used == "gemini-3.5-flash-lite"
    assert radar.calls_today == 3
    assert radar.escalator_calls_today == 1
