"""
analysis/street_data.py — Analyst ratings, the last earnings surprise and insider trades per
stock from Nasdaq's free endpoints, plus short interest from FINRA (Nasdaq only has it for
Nasdaq-listed stocks). Both work from Render; Yahoo doesn't.

Tested against a year of daily prices for the 77-stock watchlist (Dec 2025 – Dec 2026), asking
"does the top 30% by this beat the average stock over the next 5 trading days?":
  - short interest: the most-shorted 30% (by days to cover) trailed by ~0.3–0.5% every 5 days
    (t -1.6 to -2.6), on both NYSE and Nasdaq, though weaker in the second half of the year;
    skipping them also helped the bot's replay of Oct 27 – Dec 7 (+0.2% → +1.6%);
  - analyst targets and ratings, earnings beats and price momentum: no edge (all near zero).
So only short interest feeds the paper bot; the rest is shown on the dashboard for information.
shortcut: one year of one watchlist; re-test once more history has built up.
"""

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Optional

import requests

from analysis.price_client import _NASDAQ_HEADERS
from database.db import cache_get, cache_set

logger = logging.getLogger("street_data")

_API = "https://api.nasdaq.com/api"
_FINRA = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
_CACHE_MINUTES = 12 * 60   # these change at most once a day
MOST_SHORTED_PCT = 0.30    # the paper bot skips buys in this share of the watchlist


def _get(path: str) -> dict:
    try:
        r = requests.get(f"{_API}/{path}", headers=_NASDAQ_HEADERS, timeout=10)
        return ((r.json() or {}).get("data") or {}) if r.ok else {}
    except Exception as e:
        logger.debug(f"Nasdaq {path} failed: {e}")
        return {}


def _num(v) -> Optional[float]:
    try:
        return float(str(v).replace(",", "").replace("$", ""))
    except (TypeError, ValueError):
        return None


def _latest(rows: list[dict], date_key: str) -> dict:
    """The row with the newest MM/DD/YYYY date."""
    def when(r):
        try:
            return datetime.strptime(r.get(date_key) or "", "%m/%d/%Y")
        except ValueError:
            return datetime.min
    return max(rows, key=when)


def _one(ticker: str) -> dict:
    out = {}
    c = _get(f"analyst/{ticker}/targetprice").get("consensusOverview") or {}
    if c:
        out.update(analyst_buy=c.get("buy"), analyst_hold=c.get("hold"), analyst_sell=c.get("sell"),
                   price_target=_num(c.get("priceTarget")))
    rows = (_get(f"company/{ticker}/earnings-surprise").get("earningsSurpriseTable") or {}).get("rows") or []
    if rows:
        last = _latest(rows, "dateReported")
        out.update(earnings_surprise_pct=_num(last.get("percentageSurprise")), earnings_reported=last.get("dateReported"))
    rows = (_get(f"company/{ticker}/insider-trades?limit=1&type=ALL").get("numberOfTrades") or {}).get("rows") or []
    counts = {r.get("insiderTrade"): _num(r.get("months3")) for r in rows}
    if counts:
        out.update(insider_buys_3m=counts.get("Number of Open Market Buys"), insider_sells_3m=counts.get("Number of Sells"))
    return out


def _short_interest(tickers: list[str]) -> dict[str, dict]:
    """Latest days to cover per ticker from FINRA: every exchange, one request, no key.
    Published twice a month, about a week after each settlement date."""
    today = date.today()
    body = {"limit": 5000,
            "domainFilters": [{"fieldName": "symbolCode", "values": tickers}],
            "dateRangeFilters": [{"fieldName": "settlementDate", "startDate": (today - timedelta(days=60)).isoformat(),
                                  "endDate": today.isoformat()}],
            "fields": ["symbolCode", "settlementDate", "daysToCoverQuantity"]}
    try:
        r = requests.post(_FINRA, json=body, headers={"Accept": "application/json"}, timeout=20)
        rows = r.json() if r.ok and r.content else []
    except Exception as e:
        logger.warning(f"FINRA short interest failed: {e}")
        return {}
    out = {}
    for row in sorted(rows, key=lambda x: x.get("settlementDate") or ""):  # newest last, so it wins
        if row.get("daysToCoverQuantity") is not None:
            out[row["symbolCode"]] = {"days_to_cover": float(row["daysToCoverQuantity"]),
                                      "short_as_of": row["settlementDate"]}
    return out


def fetch_street_data(tickers: list[str]) -> dict[str, dict]:
    """{ticker: {...}} for every ticker with any data. Cached for 12 hours, but only once
    short interest came back (the bot needs it), so a failed fetch is retried next run."""
    cached = cache_get("street_data", _CACHE_MINUTES) or {}
    missing = [t for t in tickers if t not in cached]
    if missing:
        with ThreadPoolExecutor(max_workers=24) as ex:  # Nasdaq takes 1-3s a request; 24 at once was fine
            got = dict(zip(missing, ex.map(_one, missing)))
        short = _short_interest(missing)
        for t, si in short.items():
            if t in got:
                got[t].update(si)
        fresh = {t: d for t, d in got.items() if d}
        logger.info(f"Street data: {len(fresh)} of {len(missing)} stocks, short interest for {len(short)}")
        cached.update(fresh)
        if short:
            cache_set("street_data", cached)
    return {t: cached[t] for t in tickers if t in cached}


def flag_most_shorted(recs: list[dict]) -> None:
    """Mark street["most_shorted"] on the MOST_SHORTED_PCT of recs with the highest days to cover."""
    known = [r for r in recs if (r.get("street") or {}).get("days_to_cover") is not None]
    known.sort(key=lambda r: r["street"]["days_to_cover"], reverse=True)
    cut = math.ceil(len(known) * MOST_SHORTED_PCT)
    for i, r in enumerate(known):
        r["street"]["most_shorted"] = i < cut
