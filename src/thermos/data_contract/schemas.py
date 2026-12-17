"""Esquemas Pydantic y parsers puros Point-in-Time para fuentes de $0/mes."""

from __future__ import annotations

import csv
import io
import re
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, model_validator

_PAGE_TITLE_RE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.DOTALL | re.IGNORECASE)


def normalize_epoch_ms(value: int | float | str) -> int:
    """Normaliza epoch UTC en s (10d), ms (13d), us (16d) o ns (19d) a milisegundos."""
    raw = int(float(str(value).strip()))
    if raw <= 0:
        raise ValueError(f"Timestamp epoch inválido: {value!r}")
    digits = len(str(raw))
    if digits <= 10:
        return raw * 1_000
    if digits <= 13:
        return raw
    if digits <= 16:
        return raw // 1_000
    return raw // 1_000_000


def _parse_iso_or_space_utc_ms(text: str) -> int:
    cleaned = text.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp() * 1000)


class PITBaseRecord(BaseModel):
    """Registro base que garantiza causalidad: available_ts_ms >= event_ts_ms."""

    event_ts_ms: int
    available_ts_ms: int

    @model_validator(mode="after")
    def _validate_causality(self) -> PITBaseRecord:
        if self.available_ts_ms < self.event_ts_ms:
            raise ValueError(
                f"Violación causal PIT: available_ts_ms ({self.available_ts_ms}) "
                f"< event_ts_ms ({self.event_ts_ms})"
            )
        return self


class OHLCVBar(PITBaseRecord):
    symbol: str
    open_ts_ms: int
    close_ts_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    taker_buy_volume: float = 0.0
    source: str = "binance_um"


class DerivsMetricsPoint(PITBaseRecord):
    symbol: str
    sum_open_interest: float
    sum_open_interest_value: float
    count_toptrader_ls_ratio: float
    sum_toptrader_ls_ratio: float
    count_ls_ratio: float
    sum_taker_ls_vol_ratio: float


class FundingPoint(PITBaseRecord):
    symbol: str
    funding_rate: float
    interval_hours: int = Field(ge=1, le=24)
    source: str


class DVOLBar(PITBaseRecord):
    currency: str
    open: float
    high: float
    low: float
    close: float


class GDELTGKGRecord(PITBaseRecord):
    gkg_record_id: str
    source_domain: str
    url: str
    themes: str
    tone: float
    positive_score: float
    negative_score: float
    polarity: float
    word_count: int
    gcam_anxiety_raw: float
    page_title: str = ""


class WikimediaAttentionPoint(PITBaseRecord):
    article: str
    views: int


def _is_numeric_cell(cell: str) -> bool:
    try:
        float(cell.strip())
        return True
    except ValueError:
        return False


def parse_binance_klines_csv(
    csv_text: str,
    symbol: str,
    source: str = "binance_um",
    lag_ms: int = 0,
) -> list[OHLCVBar]:
    """Parsea CSVs de klines de Binance Vision (con o sin header y en ms o us)."""
    bars: list[OHLCVBar] = []
    reader = csv.reader(io.StringIO(csv_text))
    for idx, row in enumerate(reader):
        if not row or len(row) < 7:
            continue
        if idx == 0 and not _is_numeric_cell(row[0]):
            continue
        open_ms = normalize_epoch_ms(row[0])
        close_ms = normalize_epoch_ms(row[6])
        taker_buy = float(row[9]) if len(row) > 9 and row[9] else 0.0
        bars.append(
            OHLCVBar(
                symbol=symbol,
                open_ts_ms=open_ms,
                close_ts_ms=close_ms,
                event_ts_ms=close_ms,
                available_ts_ms=close_ms + lag_ms,
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=float(row[5]),
                taker_buy_volume=taker_buy,
                source=source,
            )
        )
    return bars


def _safe_float(val: str | None, default: float = 0.0) -> float:
    s = (val or "").strip()
    return float(s) if s else default


def parse_binance_metrics_csv(
    csv_text: str,
    lag_ms: int = 60_000,
) -> list[DerivsMetricsPoint]:
    """Parsea CSVs de 5m `futures/um/daily/metrics` de Binance Vision."""
    points: list[DerivsMetricsPoint] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        if not (row.get("sum_open_interest") or "").strip():
            continue
        ts_ms = _parse_iso_or_space_utc_ms(row["create_time"])
        points.append(
            DerivsMetricsPoint(
                symbol=row["symbol"].strip(),
                event_ts_ms=ts_ms,
                available_ts_ms=ts_ms + lag_ms,
                sum_open_interest=float(row["sum_open_interest"]),
                sum_open_interest_value=_safe_float(row.get("sum_open_interest_value"), 0.0),
                count_toptrader_ls_ratio=_safe_float(row.get("count_toptrader_long_short_ratio"), 1.0),
                sum_toptrader_ls_ratio=_safe_float(row.get("sum_toptrader_long_short_ratio"), 1.0),
                count_ls_ratio=_safe_float(row.get("count_long_short_ratio"), 1.0),
                sum_taker_ls_vol_ratio=_safe_float(row.get("sum_taker_long_short_vol_ratio"), 1.0),
            )
        )
    return points


def parse_binance_funding_csv(
    csv_text: str,
    symbol: str,
    lag_ms: int = 5_000,
) -> list[FundingPoint]:
    """Parsea CSVs mensuales `fundingRate` de Binance Vision."""
    points: list[FundingPoint] = []
    reader = csv.reader(io.StringIO(csv_text))
    for idx, row in enumerate(reader):
        if not row or len(row) < 3:
            continue
        if idx == 0 and not _is_numeric_cell(row[0]):
            continue
        ts_ms = normalize_epoch_ms(row[0])
        points.append(
            FundingPoint(
                symbol=symbol,
                event_ts_ms=ts_ms,
                available_ts_ms=ts_ms + lag_ms,
                interval_hours=int(float(row[1])),
                funding_rate=float(row[2]),
                source="binance_um",
            )
        )
    return points


def parse_hyperliquid_funding_json(
    records: list[dict[str, Any]],
    coin: str,
    lag_ms: int = 5_000,
) -> list[FundingPoint]:
    """Parsea respuesta `fundingHistory` de Hyperliquid /info (intervalo horario 1h)."""
    points: list[FundingPoint] = []
    for rec in records:
        ts_ms = normalize_epoch_ms(rec["time"])
        points.append(
            FundingPoint(
                symbol=coin,
                event_ts_ms=ts_ms,
                available_ts_ms=ts_ms + lag_ms,
                funding_rate=float(rec["fundingRate"]),
                interval_hours=1,
                source="hyperliquid",
            )
        )
    return points


def parse_hyperliquid_candles_json(
    records: list[dict[str, Any]],
    coin: str,
    lag_ms: int = 0,
) -> list[OHLCVBar]:
    """Parsea respuesta `candleSnapshot` de Hyperliquid /info."""
    bars: list[OHLCVBar] = []
    for rec in records:
        open_ms = normalize_epoch_ms(rec["t"])
        close_ms = normalize_epoch_ms(rec["T"])
        bars.append(
            OHLCVBar(
                symbol=coin,
                open_ts_ms=open_ms,
                close_ts_ms=close_ms,
                event_ts_ms=close_ms,
                available_ts_ms=close_ms + lag_ms,
                open=float(rec["o"]),
                high=float(rec["h"]),
                low=float(rec["l"]),
                close=float(rec["c"]),
                volume=float(rec["v"]),
                source="hyperliquid",
            )
        )
    return bars


def parse_deribit_dvol_json(
    payload: dict[str, Any],
    currency: str,
    resolution_ms: int = 3_600_000,
    lag_ms: int = 30_000,
) -> list[DVOLBar]:
    """Parsea velas de volatilidad implícita Deribit DVOL (`[ts, o, h, l, c]`)."""
    data = payload.get("result", {}).get("data", [])
    bars: list[DVOLBar] = []
    for row in data:
        open_ms = normalize_epoch_ms(row[0])
        close_ms = open_ms + resolution_ms - 1
        bars.append(
            DVOLBar(
                currency=currency,
                event_ts_ms=close_ms,
                available_ts_ms=close_ms + lag_ms,
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
            )
        )
    return bars


def _extract_gcam_anxiety(gcam_str: str) -> float:
    """Extrae densidad de ansiedad/miedo desde GCAM (LIWC Anx `c12.11` o Regressive Imagery)."""
    if not gcam_str:
        return 0.0
    wc = 0.0
    anx = 0.0
    for token in gcam_str.split(","):
        if ":" not in token:
            continue
        k, v = token.split(":", 1)
        if k == "wc":
            wc = float(v)
        elif k in ("c12.11", "c12.10", "v19.12"):
            # c12.10 = LIWC affect general; c12.11 = LIWC anxiety cuando está presente
            if k == "c12.11":
                anx += float(v)
    return (anx / wc) if wc > 0 else 0.0


def parse_gdelt_gkg_tsv(
    tsv_text: str,
    lag_ms: int = 120_000,
    theme_filter: tuple[str, ...] | None = None,
) -> list[GDELTGKGRecord]:
    """Parsea GDELT 2.0 GKG (27 cols sin header) usando DATEADDED (`col[1]`) como `t_ingest`."""
    records: list[GDELTGKGRecord] = []
    for line in tsv_text.splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) < 18:
            continue
        themes = cols[8]
        if theme_filter and not any(t in themes for t in theme_filter):
            continue
        date_str = cols[1].strip()
        if len(date_str) != 14 or not date_str.isdigit():
            continue
        dt = datetime.strptime(date_str, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        ingest_ms = int(dt.timestamp() * 1000)

        tone_parts = cols[15].split(",") if cols[15] else []
        if len(tone_parts) < 7:
            continue
        extras = cols[26] if len(cols) > 26 else ""
        title_match = _PAGE_TITLE_RE.search(extras)
        page_title = title_match.group(1).strip() if title_match else ""

        records.append(
            GDELTGKGRecord(
                gkg_record_id=cols[0].strip(),
                event_ts_ms=ingest_ms,
                available_ts_ms=ingest_ms + lag_ms,
                source_domain=cols[3].strip(),
                url=cols[4].strip(),
                themes=themes,
                tone=float(tone_parts[0]),
                positive_score=float(tone_parts[1]),
                negative_score=float(tone_parts[2]),
                polarity=float(tone_parts[3]),
                word_count=int(float(tone_parts[6])),
                gcam_anxiety_raw=_extract_gcam_anxiety(cols[17]),
                page_title=page_title,
            )
        )
    return records


def parse_wikimedia_pageviews_json(
    payload: dict[str, Any],
    next_day_utc_hour: int = 4,
) -> list[WikimediaAttentionPoint]:
    """Parsea pageviews diarios (`/user/`). Disponible el día D+1 a las 04:00 UTC."""
    items = payload.get("items", [])
    points: list[WikimediaAttentionPoint] = []
    for item in items:
        ts_str = str(item["timestamp"])[:8]  # YYYYMMDD
        day_start = datetime.strptime(ts_str, "%Y%m%d").replace(tzinfo=timezone.utc)
        day_end_ms = int(day_start.timestamp() * 1000) + 86_400_000 - 1
        avail_ms = int(day_start.timestamp() * 1000) + 86_400_000 + next_day_utc_hour * 3_600_000
        points.append(
            WikimediaAttentionPoint(
                article=str(item["article"]),
                event_ts_ms=day_end_ms,
                available_ts_ms=avail_ms,
                views=int(item["views"]),
            )
        )
    return points
