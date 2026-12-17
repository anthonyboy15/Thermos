"""Etapa 1 del Radar Emocional: Deduplicación y Agrupación por Evento (CPU local $0)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from thermos.nlp_sensor.news_sources import RawNewsItem

_STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "at", "by", "with",
    "as", "is", "are", "was", "were", "be", "from", "that", "this", "it", "after", "over",
    "new", "says", "amid", "into", "about", "what", "how", "why", "will", "more",
}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


@dataclass(frozen=True)
class NewsEventCluster:
    cluster_id: str
    canonical_title: str
    sample_titles: list[str]
    sample_summaries: list[str]
    sources: list[str]
    source_count: int
    tier_min: int
    priority_score: float
    latest_ts_ms: int


def cluster_news_events(
    items: list[RawNewsItem],
    sim_threshold: float = 0.32,
    window_ms: int = 3_600_000,
    max_clusters: int = 50,
) -> list[NewsEventCluster]:
    """Agrupa titulares repetidos de 50+ medios en clusters únicos priorizados por credibilidad."""
    sorted_items = sorted(items, key=lambda x: (x.weight, x.published_ts_ms), reverse=True)
    buckets: list[dict] = []

    for it in sorted_items:
        toks = _tokenize(it.title)
        matched = None
        for b in buckets:
            if abs(it.published_ts_ms - b["latest_ts_ms"]) <= window_ms and _jaccard(toks, b["tokens"]) >= sim_threshold:
                matched = b
                break
        if matched is None:
            buckets.append(
                {
                    "canonical_title": it.title,
                    "tokens": set(toks),
                    "titles": [it.title],
                    "summaries": [it.summary] if it.summary else [],
                    "sources": {it.source},
                    "tier_min": it.tier,
                    "max_weight": it.weight,
                    "latest_ts_ms": it.published_ts_ms,
                }
            )
        else:
            matched["tokens"] |= toks
            if len(matched["titles"]) < 4 and it.title not in matched["titles"]:
                matched["titles"].append(it.title)
            if len(matched["summaries"]) < 3 and it.summary:
                matched["summaries"].append(it.summary)
            matched["sources"].add(it.source)
            matched["tier_min"] = min(matched["tier_min"], it.tier)
            matched["max_weight"] = max(matched["max_weight"], it.weight)
            matched["latest_ts_ms"] = max(matched["latest_ts_ms"], it.published_ts_ms)

    import math

    clusters: list[NewsEventCluster] = []
    for b in buckets:
        n_src = len(b["sources"])
        score = float(b["max_weight"]) * (1.0 + math.log1p(n_src))
        cid = hashlib.sha1(b["canonical_title"].encode("utf-8")).hexdigest()[:12]
        clusters.append(
            NewsEventCluster(
                cluster_id=cid,
                canonical_title=b["canonical_title"],
                sample_titles=b["titles"],
                sample_summaries=b["summaries"],
                sources=sorted(b["sources"]),
                source_count=n_src,
                tier_min=b["tier_min"],
                priority_score=round(score, 3),
                latest_ts_ms=b["latest_ts_ms"],
            )
        )

    clusters.sort(key=lambda c: (c.priority_score, c.latest_ts_ms), reverse=True)
    return clusters[:max_clusters]
