"""
analysis/recommender.py — Master pipeline
Sentiment → Indicators → Fundamentals → Short/Long predictions

PATCHED (always-HOLD fix):
  Added apply_ranked_signals() which reranks STRONG BUY / BUY / HOLD / SELL
  / STRONG SELL based on percentile rank across the watchlist instead of
  absolute thresholds. This guarantees we always surface conviction picks
  even when sentiment composites are clustered tightly around 0.
"""

import logging
from collections import defaultdict
import config
from analysis.sentiment import score_sentiment, classify_sentiment
from analysis.indicators import compute_all as compute_technicals
from analysis.fundamentals import fetch_fundamentals
from analysis.street_data import fetch_street_data, flag_most_shorted
from analysis.timeframe import (
    short_term_prediction,
    long_term_prediction,
)

logger = logging.getLogger("recommender")


def enrich_with_sentiment(mentions: list[dict]) -> list[dict]:
    for m in mentions:
        text = m.get("raw_text") or m.get("title", "")
        score = score_sentiment(text)
        m["sentiment_score"] = score
        m["sentiment_label"] = classify_sentiment(score)
        m["weighted_score"]  = round(score * m.get("traction", 1.0), 4)
    return mentions


def aggregate_by_ticker(mentions: list[dict]) -> dict:
    groups: dict[str, list] = defaultdict(list)
    for m in mentions:
        groups[m["ticker"]].append(m)

    aggregated = {}
    for ticker, items in groups.items():
        if not items:
            continue

        n          = len(items)
        sentiments = [i["sentiment_score"] for i in items]
        tractions  = [i["traction"] for i in items]
        weighted   = [i["weighted_score"] for i in items]
        labels     = [i["sentiment_label"] for i in items]

        bullish_n = labels.count("bullish")
        bearish_n = labels.count("bearish")
        neutral_n = labels.count("neutral")

        avg_sent   = sum(sentiments) / n
        total_tr   = sum(tractions)
        avg_w      = sum(weighted) / n

        composite = round(
            0.6 * avg_w + 0.4 * (avg_sent * min(total_tr / 5, 1.0)), 4
        )

        # legacy signal — REPLACED by apply_ranked_signals() below
        # but kept here as a placeholder so the schema is consistent
        if composite >= config.SENTIMENT_BUY:
            signal = "BUY"
        elif composite <= config.SENTIMENT_AVOID:
            signal = "AVOID"
        else:
            signal = "NEUTRAL"

        sources = list({i["source"] for i in items})
        top_m   = sorted(items, key=lambda x: abs(x["weighted_score"]), reverse=True)[:5]

        aggregated[ticker] = {
            "ticker":          ticker,
            "mention_count":   n,
            "avg_sentiment":   round(avg_sent, 4),
            "total_traction":  round(total_tr, 4),
            "composite_score": composite,
            "signal":          signal,
            "bullish_pct":     round(bullish_n / n * 100, 1),
            "bearish_pct":     round(bearish_n / n * 100, 1),
            "neutral_pct":     round(neutral_n / n * 100, 1),
            "sources":         sources,
            "top_mentions":    [
                {
                    "source":          i["source"],
                    "source_type":     i.get("source_type", ""),
                    "title":           i.get("title", ""),
                    "sentiment_score": i["sentiment_score"],
                    "sentiment_label": i["sentiment_label"],
                    "traction":        i["traction"],
                    "url":             i.get("url", ""),
                    "created_at":      i.get("created_at", ""),
                }
                for i in top_m
            ],
        }

    return aggregated


# ─── NEW: relative-ranking signal assignment ──────────────────────────────────

def apply_ranked_signals(
    results: list[dict],
    top_pct: float = 0.10,
    buy_pct: float = 0.30,
    sell_pct: float = 0.70,
    bottom_pct: float = 0.90,
) -> None:
    """
    Reassign STRONG BUY / BUY / HOLD / SELL / STRONG SELL based on percentile
    rank of the composite score across the watchlist, instead of absolute
    thresholds. Mutates `results` in place.

    Default cutoffs (rank 0 = highest composite):
        rank percentile  <  10%   →  STRONG BUY
        rank percentile  <  30%   →  BUY
        rank percentile  in 30–70% →  HOLD
        rank percentile  >  70%   →  SELL
        rank percentile  >  90%   →  STRONG SELL

    Why: composites cluster near 0 because most financial news is neutral and
    the traction-weighting in aggregate_by_ticker further compresses scores.
    Absolute-threshold logic resolves nearly everything to HOLD. Ranking
    fixes the symptom directly and matches how real quant equity strategies
    operate (top vs bottom decile, not absolute cutoffs).
    """
    if not results or len(results) < 5:
        return  # not enough cross-section to rank meaningfully

    for tf in ("short_term", "long_term"):
        scored = [(r, (r.get(tf) or {}).get("composite_score")) for r in results]
        scored = [(r, s) for r, s in scored if s is not None]
        if len(scored) < 5:
            continue

        scored.sort(key=lambda x: x[1], reverse=True)
        n = len(scored)

        for rank, (r, _score) in enumerate(scored):
            pct = rank / n
            if pct < top_pct:
                new_signal = "STRONG BUY"
            elif pct < buy_pct:
                new_signal = "BUY"
            elif pct < sell_pct:
                new_signal = "HOLD"
            elif pct < bottom_pct:
                new_signal = "SELL"
            else:
                new_signal = "STRONG SELL"

            # Rebuild, not just relabel: stop-loss, targets, size and wording all depend on the
            # signal, and a relabelled HOLD kept a target closer than its stop.
            sent, tech = r.get("composite_score") or 0.0, r.get("technicals")
            try:
                r[tf] = (short_term_prediction(sent, tech, r["ticker"], signal=new_signal) if tf == "short_term"
                         else long_term_prediction(sent, tech, r.get("fundamentals"), r["ticker"], signal=new_signal))
            except Exception as e:
                logger.warning(f"could not rebuild {tf} for {r.get('ticker')} after rerank: {e}")
                r[tf]["signal"] = new_signal

    # Also refresh top-level legacy signal based on short_term ranking
    sig_map = {
        "STRONG BUY": "BUY", "BUY": "BUY",
        "HOLD": "NEUTRAL",
        "SELL": "AVOID", "STRONG SELL": "AVOID",
    }
    for r in results:
        st_sig = (r.get("short_term") or {}).get("signal")
        if st_sig:
            r["signal"] = sig_map.get(st_sig, r.get("signal", "NEUTRAL"))


# ─── Main pipeline ────────────────────────────────────────────────────────────

def build_recommendations(mentions: list[dict]) -> list[dict]:
    """
    Full pipeline:
      1. Score sentiment on all mentions
      2. Aggregate by ticker
      3. For each ticker: fetch technical indicators + fundamentals
      4. Build short-term AND long-term predictions
      5. Apply relative-ranking signal assignment (NEW)
      6. Sort and return
    """
    if not mentions:
        logger.warning("No mentions to process.")
        return []

    logger.info(f"Scoring {len(mentions)} mentions…")
    mentions = enrich_with_sentiment(mentions)

    logger.info("Aggregating by ticker…")
    by_ticker = aggregate_by_ticker(mentions)

    filtered = {k: v for k, v in by_ticker.items()
                if v["total_traction"] >= config.MIN_TRACTION}

    logger.info(f"Fetching data for {len(filtered)} tickers…")
    results = []

    # Fetch prices/technicals for all tickers in parallel (much faster).
    from concurrent.futures import ThreadPoolExecutor
    def _tech(tk):
        try:
            return compute_technicals(tk)
        except Exception as e:
            logger.warning(f"Technical error for {tk}: {e}")
            return None
    # Analyst / earnings / short-interest data downloads at the same time.
    with ThreadPoolExecutor(max_workers=1) as _bg, ThreadPoolExecutor(max_workers=12) as _ex:
        _street = _bg.submit(fetch_street_data, list(filtered))
        _tech_map = dict(zip(filtered.keys(), _ex.map(_tech, list(filtered.keys()))))
    try:
        street = _street.result()
    except Exception as e:
        logger.warning(f"Street data unavailable: {e}")
        street = {}

    for ticker, data in filtered.items():
        sent_score = data["composite_score"]

        # ── Technical indicators (price history, RSI, MACD, etc.) ──────────
        tech = None
        try:
            tech = _tech_map.get(ticker)
            if tech:
                data["price"]      = tech.get("price")
                data["change_pct"] = tech.get("change_pct")
                data["week52_high"]= tech.get("week52_high")
                data["week52_low"] = tech.get("week52_low")
                data["market_cap"] = tech.get("market_cap")
                data["rsi"]        = tech.get("rsi")
                data["atr"]        = tech.get("atr")
                data["trend"]      = tech.get("trend")
                data["technicals"] = tech
        except Exception as e:
            logger.warning(f"Technical error for {ticker}: {e}")

        if not tech:
            data.update({"price": None, "change_pct": None,
                         "week52_high": None, "week52_low": None,
                         "market_cap": None, "rsi": None, "atr": None})

        # ── Fundamentals ────────────────────────────────────────────────────
        fund = None
        try:
            fund = fetch_fundamentals(ticker)
            if fund:
                data["fundamentals"] = fund
        except Exception as e:
            logger.warning(f"Fundamental error for {ticker}: {e}")
        data["street"] = street.get(ticker)

        # ── Short-term prediction ────────────────────────────────────────────
        try:
            data["short_term"] = short_term_prediction(sent_score, tech, ticker)
        except Exception as e:
            logger.warning(f"Short-term prediction error for {ticker}: {e}")
            data["short_term"] = None

        # ── Long-term prediction ─────────────────────────────────────────────
        try:
            data["long_term"] = long_term_prediction(sent_score, tech, fund, ticker)
        except Exception as e:
            logger.warning(f"Long-term prediction error for {ticker}: {e}")
            data["long_term"] = None

        results.append(data)

    # ── NEW: rerank signals by percentile across the watchlist ──────────────
    apply_ranked_signals(results)
    flag_most_shorted(results)

    # Sort: strong buy first, then buy, neutral, sell, strong sell
    def sort_key(r):
        st = r.get("short_term") or {}
        sig_order = {"STRONG BUY": 0, "BUY": 1, "HOLD": 2, "SELL": 3, "STRONG SELL": 4}
        st_sig = sig_order.get(st.get("signal", "HOLD"), 2)
        return (st_sig, -(r["composite_score"]))

    results.sort(key=sort_key)

    logger.info(f"Built {len(results)} recommendations.")
    return results
