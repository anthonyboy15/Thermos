"""Colectores públicos gratuitos ($0/mes) para derivados, DVOL y Hyperliquid /info."""

from __future__ import annotations

import io
import time
import zipfile
from datetime import datetime, timezone
from typing import Any

import httpx

from thermos.data_contract.schemas import (
    DerivsMetricsPoint,
    DVOLBar,
    FundingPoint,
    OHLCVBar,
    parse_binance_funding_csv,
    parse_binance_klines_csv,
    parse_binance_metrics_csv,
    parse_deribit_dvol_json,
    parse_hyperliquid_candles_json,
    parse_hyperliquid_funding_json,
)

DEFAULT_UA = "ThermosQuantResearch/0.1 (contact: research@thermos.local)"


def _extract_single_zip_text(content: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        name = zf.namelist()[0]
        return zf.open(name).read().decode("utf-8", errors="replace")


class DerivativesCollector:
    """Cliente síncrono/reutilizable para Binance Vision, Hyperliquid /info y Deribit DVOL."""

    def __init__(self, timeout: float = 20.0, user_agent: str = DEFAULT_UA) -> None:
        self.client = httpx.Client(timeout=timeout, headers={"User-Agent": user_agent}, follow_redirects=True)

    def close(self) -> None:
        self.client.close()

    def _request_with_retry(
        self,
        method: str,
        url: str,
        max_retries: int = 8,
        base_delay: float = 3.0,
        **kwargs: Any,
    ) -> httpx.Response:
        for attempt in range(max_retries + 1):
            resp = self.client.request(method, url, **kwargs)
            if resp.status_code not in (429, 500, 502, 503, 504):
                resp.raise_for_status()
                return resp
            if attempt == max_retries:
                resp.raise_for_status()
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else base_delay * (2**attempt)
            time.sleep(min(wait_s, 60.0))
        raise RuntimeError("Unreachable retry state")

    def fetch_binance_um_klines_month(self, symbol: str, interval: str, year_month: str) -> list[OHLCVBar]:
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{year_month}.zip"
        resp = self.client.get(url)
        resp.raise_for_status()
        return parse_binance_klines_csv(_extract_single_zip_text(resp.content), symbol=symbol, source="binance_um")

    def fetch_binance_spot_klines_month(self, symbol: str, interval: str, year_month: str) -> list[OHLCVBar]:
        url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{year_month}.zip"
        resp = self.client.get(url)
        resp.raise_for_status()
        return parse_binance_klines_csv(_extract_single_zip_text(resp.content), symbol=symbol, source="binance_spot")

    def fetch_binance_metrics_day(self, symbol: str, date_str: str) -> list[DerivsMetricsPoint]:
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{date_str}.zip"
        resp = self.client.get(url)
        resp.raise_for_status()
        return parse_binance_metrics_csv(_extract_single_zip_text(resp.content))

    def fetch_binance_funding_month(self, symbol: str, year_month: str) -> list[FundingPoint]:
        url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{year_month}.zip"
        resp = self.client.get(url)
        resp.raise_for_status()
        return parse_binance_funding_csv(_extract_single_zip_text(resp.content), symbol=symbol)

    def fetch_hyperliquid_funding_history(
        self, coin: str, start_ms: int, end_ms: int
    ) -> list[FundingPoint]:
        """Pagina el histórico horario (1h) de funding en Hyperliquid /info."""
        all_rows: list[dict[str, Any]] = []
        cursor = start_ms
        while cursor < end_ms:
            resp = self._request_with_retry(
                "POST",
                "https://api.hyperliquid.xyz/info",
                json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": end_ms},
            )
            batch = resp.json()
            if not batch:
                break
            all_rows.extend(batch)
            last_time = int(batch[-1]["time"])
            if len(batch) < 500 or last_time >= end_ms or last_time < cursor:
                break
            cursor = last_time + 1
            time.sleep(0.6)
        return parse_hyperliquid_funding_json(all_rows, coin=coin)

    def fetch_hyperliquid_candles(
        self, coin: str, interval: str, start_ms: int, end_ms: int
    ) -> list[OHLCVBar]:
        resp = self._request_with_retry(
            "POST",
            "https://api.hyperliquid.xyz/info",
            json={
                "type": "candleSnapshot",
                "req": {"coin": coin, "interval": interval, "startTime": start_ms, "endTime": end_ms},
            },
        )
        return parse_hyperliquid_candles_json(resp.json(), coin=coin)

    def fetch_hyperliquid_meta_and_ctxs(self) -> Any:
        resp = self._request_with_retry("POST", "https://api.hyperliquid.xyz/info", json={"type": "metaAndAssetCtxs"})
        return resp.json()

    def fetch_deribit_dvol(
        self, currency: str, start_ms: int, end_ms: int, resolution: str = "3600"
    ) -> list[DVOLBar]:
        """Pagina hacia atrás usando `continuation` (Deribit limita a 1,000 velas/req)."""
        res_ms = int(resolution) * 1000 if resolution.isdigit() else 86_400_000
        seen: dict[int, DVOLBar] = {}
        cursor_end = end_ms
        while cursor_end > start_ms:
            resp = self._request_with_retry(
                "GET",
                "https://www.deribit.com/api/v2/public/get_volatility_index_data",
                params={
                    "currency": currency,
                    "start_timestamp": start_ms,
                    "end_timestamp": cursor_end,
                    "resolution": resolution,
                },
            )
            payload = resp.json()
            result = payload.get("result", {})
            batch = parse_deribit_dvol_json(payload, currency=currency, resolution_ms=res_ms)
            if not batch:
                break
            for bar in batch:
                seen[bar.event_ts_ms] = bar
            cont = result.get("continuation")
            if cont is None or int(cont) >= cursor_end or int(cont) < start_ms:
                break
            cursor_end = int(cont)
            time.sleep(0.15)
        return [seen[k] for k in sorted(seen)]


def utc_ms(year: int, month: int, day: int, hour: int = 0) -> int:
    return int(datetime(year, month, day, hour, tzinfo=timezone.utc).timestamp() * 1000)
