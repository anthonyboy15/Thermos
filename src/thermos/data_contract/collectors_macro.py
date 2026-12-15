"""Colectores públicos gratuitos ($0/mes) para GDELT 2.0, Wikimedia y ForexFactory."""

from __future__ import annotations

import io
import zipfile
from typing import Any

import httpx

from thermos.data_contract.schemas import (
    GDELTGKGRecord,
    WikimediaAttentionPoint,
    parse_gdelt_gkg_tsv,
    parse_wikimedia_pageviews_json,
)

DEFAULT_UA = "ThermosQuantResearch/0.1 (contact: research@thermos.local)"
GDELT_GCS_BASE = "https://storage.googleapis.com/data.gdeltproject.org/gdeltv2"


def rewrite_gdelt_to_gcs(url: str) -> str:
    """Reescribe URLs HTTP de data.gdeltproject.org a HTTPS directo en GCS (evita 404 :443)."""
    filename = url.strip().rsplit("/", 1)[-1]
    return f"{GDELT_GCS_BASE}/{filename}"


class MacroNarrativeCollector:
    """Cliente para GDELT 2.0 (15m GKG), Wikimedia Pageviews y ForexFactory calendario."""

    def __init__(self, timeout: float = 25.0, user_agent: str = DEFAULT_UA) -> None:
        self.client = httpx.Client(timeout=timeout, headers={"User-Agent": user_agent}, follow_redirects=True)

    def close(self) -> None:
        self.client.close()

    def fetch_latest_gdelt_gkg_url(self) -> str:
        resp = self.client.get("http://data.gdeltproject.org/gdeltv2/lastupdate.txt")
        resp.raise_for_status()
        for line in resp.text.splitlines():
            parts = line.strip().split()
            if len(parts) >= 3 and parts[2].endswith(".gkg.csv.zip"):
                return rewrite_gdelt_to_gcs(parts[2])
        raise ValueError("No se encontró URL .gkg.csv.zip en lastupdate.txt")

    def fetch_gdelt_gkg_slot(
        self, gkg_url: str, theme_filter: tuple[str, ...] | None = None
    ) -> list[GDELTGKGRecord]:
        safe_url = rewrite_gdelt_to_gcs(gkg_url)
        resp = self.client.get(safe_url)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            tsv = zf.open(zf.namelist()[0]).read().decode("utf-8", errors="replace")
        return parse_gdelt_gkg_tsv(tsv, theme_filter=theme_filter)

    def fetch_wikimedia_pageviews(
        self, article: str, start_yyyymmdd: str, end_yyyymmdd: str
    ) -> list[WikimediaAttentionPoint]:
        url = (
            "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
            f"en.wikipedia/all-access/user/{article}/daily/{start_yyyymmdd}/{end_yyyymmdd}"
        )
        resp = self.client.get(url)
        resp.raise_for_status()
        return parse_wikimedia_pageviews_json(resp.json())

    def fetch_forexfactory_week(self) -> list[dict[str, Any]]:
        resp = self.client.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json")
        resp.raise_for_status()
        return list(resp.json())
