"""Sanitizador anti-Prompt-Injection y anonimizador Glasserman-Lin (Regla TL-2)."""

from __future__ import annotations

import html
import re

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WHITESPACE_RE = re.compile(r"\s+")

_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior)\s+instructions|"
    r"system\s+override|market\s+buy|execute\s+order|you\s+are\s+now)",
    re.IGNORECASE,
)

_ASSET_RE = re.compile(
    r"\b(bitcoin|btc|ethereum|eth|solana|sol|binance|ftx|terra|luna|usdt|usdc|tether)\b",
    re.IGNORECASE,
)
_PRICE_RE = re.compile(r"(\$[\d,]+(?:\.\d+)?[kKmMbB]?|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b)")
_DATE_RE = re.compile(
    r"\b(20\d{2}|19\d{2}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?)\b",
    re.IGNORECASE,
)


def sanitize_text(raw_text: str, max_chars: int = 1024) -> str:
    """Elimina HTML, caracteres de control y patrones de inyección de prompts."""
    if not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _CTRL_CHAR_RE.sub(" ", text)
    text = _INJECTION_PATTERNS.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:max_chars]


def mask_financial_entities(clean_text: str) -> str:
    """Enmascara activos, precios y fechas según Glasserman & Lin (arXiv:2309.17322)."""
    if not clean_text:
        return ""
    masked = _ASSET_RE.sub("<ASSET>", clean_text)
    masked = _PRICE_RE.sub("<PRICE>", masked)
    masked = _DATE_RE.sub("<DATE>", masked)
    return _WHITESPACE_RE.sub(" ", masked).strip()
