"""
scrapers/base_scraper.py — Shared utilities for all scrapers
"""

import re
import logging
from datetime import datetime, timezone

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def extract_tickers(text: str, watchlist: list[str]) -> list[str]:
    """
    Find ticker mentions in a block of text: the company name ("Costco"), or the
    symbol as $AAPL, AAPL or (AAPL). Word-like symbols (config.WORD_TICKERS) only
    count in the $COST / (COST) / NASDAQ: COST forms.
    """
    found = []
    text_upper = text.upper()
    for ticker in watchlist:
        t = re.escape(ticker)
        if ticker in config.WORD_TICKERS:
            pattern = rf"(?<![A-Z])(?:\${t}|\({t}\)|(?:NYSE|NASDAQ):\s*{t})(?![A-Z])"
        else:
            pattern = rf"(?<![A-Z])\$?{t}(?![A-Z])"
        name = config.COMPANIES.get(ticker)
        if re.search(pattern, text_upper) or (
                name and re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", text)):
            found.append(ticker)
    return found


def clean_text(text: str) -> str:
    """Strip URLs, special chars, and excess whitespace."""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^\w\s$.,!?%\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def age_hours(dt: datetime) -> float:
    """Return how many hours ago a datetime was."""
    now = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = now - dt
    return delta.total_seconds() / 3600


def recency_score(hours_old: float, half_life: float = 12.0) -> float:
    """
    Exponential decay score. At 0h → 1.0, at half_life hours → 0.5.
    """
    import math
    return math.exp(-0.693 * hours_old / half_life)
