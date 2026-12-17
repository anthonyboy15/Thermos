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
