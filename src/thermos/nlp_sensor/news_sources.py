"""Catálogo jerárquico de 50+ fuentes financieras/cripto + Polymarket Gamma API ($0/mes)."""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx


@dataclass(frozen=True)
class NewsSourceSpec:
    name: str
    url: str
    tier: int  # 1=Oficial/Regulador, 2=Prensa Macro US, 3=Cripto/Seguridad/arXiv, 5=Retail/Status
    weight: float


# 50+ fuentes jerarquizadas por velocidad y credibilidad institucional
INSTITUTIONAL_NEWS_SOURCES: tuple[NewsSourceSpec, ...] = (
    # --- CAPA 1: Fuentes Primarias Oficiales y Reguladores (Peso 3.0) ---
    NewsSourceSpec("FederalReserve_Press", "https://www.federalreserve.gov/feeds/press_all.xml", 1, 3.0),
    NewsSourceSpec("FederalReserve_Monetary", "https://www.federalreserve.gov/feeds/press_monetary.xml", 1, 3.0),
    NewsSourceSpec("SEC_Press", "https://www.sec.gov/news/pressreleases.rss", 1, 3.0),
    NewsSourceSpec("SEC_Litigation", "https://www.sec.gov/rss/litigation/litreleases.xml", 1, 3.0),
    NewsSourceSpec("CFTC_Press", "https://www.cftc.gov/RSS/RSSGP/rssgp.xml", 1, 3.0),
    NewsSourceSpec("USTreasury_Press", "https://home.treasury.gov/rss/press-releases", 1, 3.0),
    NewsSourceSpec("BLS_Releases", "https://www.bls.gov/feed/bls_latest.rss", 1, 3.0),
    NewsSourceSpec("ECB_Press", "https://www.ecb.europa.eu/rss/press.html", 1, 2.8),
    NewsSourceSpec("BoE_News", "https://www.bankofengland.co.uk/rss/news", 1, 2.5),
    # --- CAPA 2: Prensa y Cables Financieros/Macro EE. UU. (Peso 2.0) ---
    NewsSourceSpec("WSJ_Markets", "https://feeds.a.dj.com/rss/RSSMarketsMain.xml", 2, 2.2),
    NewsSourceSpec("WSJ_Economy", "https://feeds.a.dj.com/rss/WSJcomUSBusiness.xml", 2, 2.0),
    NewsSourceSpec("CNBC_Finance", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664", 2, 2.0),
    NewsSourceSpec("CNBC_Economy", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258", 2, 2.0),
    NewsSourceSpec("MarketWatch_Top", "https://feeds.content.dowjones.io/public/rss/mw_topstories", 2, 2.0),
    NewsSourceSpec("MarketWatch_RealTime", "https://feeds.content.dowjones.io/public/rss/mw_realtimeheadlines", 2, 2.0),
    NewsSourceSpec("YahooFinance_News", "https://finance.yahoo.com/news/rssindex", 2, 1.8),
    NewsSourceSpec("FT_Home", "https://www.ft.com/rss/home", 2, 2.2),
    NewsSourceSpec("Investing_Macro", "https://www.investing.com/rss/news_14.rss", 2, 1.8),
    NewsSourceSpec("Investing_Crypto", "https://www.investing.com/rss/news_301.rss", 2, 1.8),
    NewsSourceSpec("SeekingAlpha_Currents", "https://seekingalpha.com/market_currents.xml", 2, 1.8),
    NewsSourceSpec("ZeroHedge", "https://feeds.feedburner.com/zerohedge/feed", 2, 1.6),
    NewsSourceSpec("Nasdaq_Markets", "https://www.nasdaq.com/feed/rssoutbound?category=Markets", 2, 1.8),
    NewsSourceSpec("Nasdaq_Crypto", "https://www.nasdaq.com/feed/rssoutbound?category=Cryptocurrencies", 2, 1.8),
    NewsSourceSpec("Forbes_Money", "https://www.forbes.com/money/feed/", 2, 1.6),
    NewsSourceSpec("Fortune_Finance", "https://fortune.com/feed/fortune-feeds/?id=3230629", 2, 1.6),
    # --- CAPA 3: Cripto-Nativo, Seguridad On-Chain y Ciencia Criptográfica (Peso 2.5) ---
    NewsSourceSpec("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/", 3, 2.5),
    NewsSourceSpec("TheBlock", "https://www.theblock.co/rss.xml", 3, 2.5),
    NewsSourceSpec("Cointelegraph", "https://cointelegraph.com/rss", 3, 2.2),
    NewsSourceSpec("Decrypt", "https://decrypt.co/feed", 3, 2.2),
    NewsSourceSpec("Blockworks", "https://blockworks.co/feed", 3, 2.5),
    NewsSourceSpec("DLNews", "https://www.dlnews.com/arc/outboundfeeds/rss/", 3, 2.4),
    NewsSourceSpec("BitcoinMagazine", "https://bitcoinmagazine.com/.rss/full/", 3, 2.0),
    NewsSourceSpec("CryptoSlate", "https://cryptoslate.com/feed/", 3, 2.0),
    NewsSourceSpec("Protos", "https://protos.com/feed/", 3, 2.2),
    NewsSourceSpec("Unchained", "https://unchainedcrypto.com/feed/", 3, 2.2),
    NewsSourceSpec("Bitcoinist", "https://bitcoinist.com/feed/", 3, 1.8),
    NewsSourceSpec("NewsBTC", "https://www.newsbtc.com/feed/", 3, 1.8),
    NewsSourceSpec("AMBcrypto", "https://ambcrypto.com/feed/", 3, 1.8),
    NewsSourceSpec("U_Today", "https://u.today/rss.xml", 3, 1.8),
    NewsSourceSpec("CryptoBriefing", "https://cryptobriefing.com/feed/", 3, 2.0),
    NewsSourceSpec("RektNews", "https://rekt.news/rss/feed.xml", 3, 2.8),
    NewsSourceSpec("BitcoinOptech", "https://bitcoinops.org/feed.xml", 3, 2.6),
    NewsSourceSpec("EthereumBlog", "https://blog.ethereum.org/feed.xml", 3, 2.6),
    NewsSourceSpec("arXiv_Cryptography", "https://rss.arxiv.org/rss/cs.CR", 3, 2.8),
    NewsSourceSpec("NIST_Cybersecurity", "https://www.nist.gov/blogs/cybersecurity-insights/rss.xml", 3, 2.6),
    # --- CAPA 5: Atención Retail Masiva y Status Operacional (Peso 1.0 contrarian / 2.5 status) ---
    NewsSourceSpec("Reddit_CryptoCurrency", "https://www.reddit.com/r/CryptoCurrency/hot/.rss?limit=25", 5, 1.0),
    NewsSourceSpec("Reddit_Bitcoin", "https://www.reddit.com/r/Bitcoin/hot/.rss?limit=25", 5, 1.0),
    NewsSourceSpec("Reddit_WallStreetBets", "https://www.reddit.com/r/wallstreetbets/hot/.rss?limit=25", 5, 1.0),
    NewsSourceSpec("Coinbase_Status", "https://status.coinbase.com/history.rss", 5, 2.5),
    NewsSourceSpec("Cloudflare_Status", "https://www.cloudflarestatus.com/history.rss", 5, 2.2),
    NewsSourceSpec("Solana_Status", "https://status.solana.com/history.rss", 5, 2.5),
)

RELEVANCE_REGEX = re.compile(
    r"\b(bitcoin|btc|ethereum|eth|solana|sol|crypto|defi|stablecoin|usdc|usdt|tether|"
    r"hyperliquid|binance|coinbase|fomc|fed|powell|cpi|inflation|interest rate|treasury|"
    r"sec|cftc|etf|blackrock|ibit|hack|exploit|breach|quantum|cryptograph|ecdsa|sha256|"
    r"sanction|liquidation|recession|tariff)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RawNewsItem:
    item_id: str
    source: str
    tier: int
    weight: float
    title: str
    summary: str
    url: str
    published_ts_ms: int


def _parse_pub_date_ms(text: str | None) -> int:
    if not text:
        return int(datetime.now(timezone.utc).timestamp() * 1000)
    s = text.strip()
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.astimezone(timezone.utc).timestamp() * 1000)
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.astimezone(timezone.utc).timestamp() * 1000)
    except Exception:
        return int(datetime.now(timezone.utc).timestamp() * 1000)


def parse_rss_or_atom_xml(xml_text: str, spec: NewsSourceSpec, limit: int = 20) -> list[RawNewsItem]:
    """Parsea feeds RSS 2.0 y Atom filtrando relevancia financiera/cripto/seguridad."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    items: list[RawNewsItem] = []
    # RSS 2.0 (<item>) y Atom (<entry>)
    nodes = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
    for node in nodes[:limit]:
        title = (
            node.findtext("title")
            or node.findtext("{http://www.w3.org/2005/Atom}title")
            or ""
        ).strip()
        summary = (
            node.findtext("description")
            or node.findtext("{http://www.w3.org/2005/Atom}summary")
            or ""
        ).strip()
        link = (node.findtext("link") or "").strip()
        if not link:
            atom_link = node.find("{http://www.w3.org/2005/Atom}link")
            if atom_link is not None:
                link = str(atom_link.attrib.get("href", "")).strip()
        pub_raw = (
            node.findtext("pubDate")
            or node.findtext("{http://www.w3.org/2005/Atom}updated")
            or node.findtext("{http://www.w3.org/2005/Atom}published")
        )
        clean_sum = re.sub(r"<[^>]+>", " ", summary)
        clean_sum = re.sub(r"\s+", " ", clean_sum).strip()[:400]
        if not title:
            continue
        # Capa 1 y Capa 3 seguridad pasan directo si contienen keyword; resto requiere match
        if not RELEVANCE_REGEX.search(f"{title} {clean_sum}"):
            continue
        iid = hashlib.sha1(f"{spec.name}|{title}|{link}".encode("utf-8")).hexdigest()[:16]
        items.append(
            RawNewsItem(
                item_id=iid,
                source=spec.name,
                tier=spec.tier,
                weight=spec.weight,
                title=title,
                summary=clean_sum,
                url=link,
                published_ts_ms=_parse_pub_date_ms(pub_raw),
            )
        )
    return items


def fetch_polymarket_signals(timeout: float = 10.0, limit: int = 25) -> list[dict[str, Any]]:
    """Consulta mercados activos de Polymarket (Capa 4: dinero real apostado en Fed/Crypto/Macro)."""
    url = "https://gamma-api.polymarket.com/markets"
    params = {"active": "true", "closed": "false", "order": "volume24hr", "ascending": "false", "limit": limit}
    try:
        r = httpx.get(url, params=params, timeout=timeout, headers={"User-Agent": "ThermosQuant/1.0"})
        r.raise_for_status()
        out = []
        for m in r.json():
            q = str(m.get("question", ""))
            if not RELEVANCE_REGEX.search(q):
                continue
            out.append(
                {
                    "question": q,
                    "volume24hr": round(float(m.get("volume24hr", 0.0) or 0.0), 1),
                    "outcomePrices": m.get("outcomePrices"),
                    "oneDayPriceChange": m.get("oneDayPriceChange"),
                }
            )
        return out[:10]
    except Exception:
        return []


def fetch_all_tier_feeds(
    sources: tuple[NewsSourceSpec, ...] = INSTITUTIONAL_NEWS_SOURCES,
    timeout: float = 8.0,
    max_workers: int = 16,
) -> tuple[list[RawNewsItem], dict[str, str]]:
    """Descarga en paralelo las 50+ fuentes tolerando fallos individuales sin bloquear."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ThermosQuantResearch/1.0)"}
    items: list[RawNewsItem] = []
    errors: dict[str, str] = {}
    seen_ids: set[str] = set()

    def _fetch_one(spec: NewsSourceSpec) -> tuple[NewsSourceSpec, list[RawNewsItem], str | None]:
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as cli:
                r = cli.get(spec.url)
                r.raise_for_status()
                return spec, parse_rss_or_atom_xml(r.text, spec), None
        except Exception as exc:
            return spec, [], type(exc).__name__

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_one, s) for s in sources]
        for fut in as_completed(futs):
            spec, parsed, err = fut.result()
            if err:
                errors[spec.name] = err
            for it in parsed:
                if it.item_id not in seen_ids:
                    seen_ids.add(it.item_id)
                    items.append(it)

    items.sort(key=lambda x: (x.published_ts_ms, x.weight), reverse=True)
    return items, errors
