"""Self-check for the paper-trading agent. Run: venv/bin/python tests/test_paper_engine.py
Uses a throwaway SQLite file, never the real (Neon) database."""

import os
import sys
import tempfile

os.environ["DATABASE_URL"] = ""   # before config loads, so .env can't point this at Neon
# Pin the sizing settings (load_dotenv never overrides these), so .env can't change the expected numbers.
os.environ.update(PORTFOLIO_SIZE="10000", RISK_PER_TRADE_PCT="2", MAX_POSITION_PCT="10", PAPER_TAX_RATE="25")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import database.db as db  # noqa: E402
db.DB_PATH = os.path.join(tempfile.mkdtemp(), "paper_test.db")
db.init_db()

from paper_trading import get_results, run_cycle  # noqa: E402
from paper_trading.engine import _sessions_held  # noqa: E402


def rec(ticker, score, price, atr=1.0, most_shorted=False):
    """A recommendation as the app builds it: news-sentiment score, price, ATR, short-interest flag."""
    return {"ticker": ticker, "composite_score": score, "price": price, "atr": atr,
            "street": {"most_shorted": most_shorted}}


# Day 1: buys the top 30% by sentiment (2 of 4), each sized to at most 10% of the account.
day1 = [rec("AAA", 0.5, 100, atr=5), rec("BBB", 0.4, 50, atr=2), rec("CCC", 0.1, 40, atr=2), rec("DDD", -0.2, 20)]
r = run_cycle(day1, spy_price=500, today="2026-11-02")
assert {(t["ticker"], t["shares"]) for t in r["trades"]} == {("AAA", 10), ("BBB", 20)}, r
assert r["cash"] == 8000 and r["equity"] == 10000 and r["benchmark"] == 10000, r
assert r["trades"][0]["reason"] == "News sentiment +0.50, #1 of 4", r

# Same day again: refreshes the snapshot, never trades twice.
again = run_cycle(day1, spy_price=500, today="2026-11-02")
assert not again["traded"] and again["trades"] == [] and again["cash"] == 8000, again

# Day 2: AAA hits its stop (1 ATR below, 95), BBB its target (1 ATR above, 52); SPY up 2%.
# Both are still top-ranked but are not bought back in the same run.
r = run_cycle([rec("AAA", 0.5, 94, atr=5), rec("BBB", 0.4, 52.5, atr=2), rec("CCC", 0.1, 40), rec("DDD", -0.2, 20)],
              spy_price=510, today="2026-11-03")
reasons = {t["ticker"]: (t["action"], t["reason"], t["pnl"]) for t in r["trades"]}
assert reasons == {"AAA": ("SELL", "Stop-loss reached", -60), "BBB": ("SELL", "Take-profit reached", 50)}, reasons
assert r["equity"] == 9990 and r["benchmark"] == 10200 and r["positions"] == 0, r

# Day 3: buy CCC; it drifts without hitting stop (38) or target (42), so it's sold after 5 trading days.
r = run_cycle([rec("CCC", 0.9, 40, atr=2)], spy_price=510, today="2026-11-04")
assert [(t["action"], t["ticker"], t["shares"]) for t in r["trades"]] == [("BUY", "CCC", 24)], r
for day in ("2026-11-05", "2026-11-06", "2026-11-09", "2026-11-10"):
    r = run_cycle([rec("CCC", 0.9, 40.5, atr=2)], spy_price=510, today=day)
    assert r["trades"] == [] and r["positions"] == 1, (day, r)
r = run_cycle([rec("CCC", 0.9, 40.5, atr=2)], spy_price=510, today="2026-11-11")
assert [(t["action"], t["ticker"], t["reason"], t["pnl"]) for t in r["trades"]] == [
    ("SELL", "CCC", "Held 5 trading days", 12)], r

# Earnings and short-interest rules: no new position in a ticker reporting soon or among the
# most shorted; the next one in the top 30% (3 of 7 here) is still bought.
r = run_cycle([rec("EEE", 0.8, 20), rec("III", 0.75, 20, most_shorted=True), rec("FFF", 0.7, 10, atr=0.5)]
              + [rec(t, -0.1, 30) for t in ("GGG", "HHH", "JJJ", "KKK")],
              spy_price=510, today="2026-11-12", reporting_soon={"EEE"})
assert [(t["ticker"], t["shares"]) for t in r["trades"]] == [("FFF", 100)], r
assert r["skipped_for_earnings"] == ["EEE"] and r["skipped_most_shorted"] == ["III"], r

# The most-shorted flag goes on the top 30% by days to cover; stocks without data are left alone.
from analysis.street_data import flag_most_shorted  # noqa: E402
rs = [{"street": {"days_to_cover": d}} for d in (1, 5, 3, 2)] + [{"street": None}]
flag_most_shorted(rs)
assert [r["street"] and r["street"]["most_shorted"] for r in rs] == [False, True, True, False, None], rs

res = get_results()
assert res["benchmark_pct"] == 2.0 and len(res["daily"]) == 9, res
assert res["realized_pnl"] == 2 and res["win_rate"] == 67, res  # AAA -60, BBB +50, CCC 24 sh x +0.50
# Tax: all 2026 trades net +$2.00, at 25% => $0.50, taken off the account value.
assert res["est_tax"] == 0.5 and res["after_tax_equity"] == round(res["equity"] - 0.5, 2), res

# Trading days held: Thanksgiving (Nov 26) doesn't count; the half day after it does.
assert _sessions_held("2026-11-25T21:30:00Z", "2026-12-02") == 4

# Which session a run belongs to (GitHub's scheduler often starts hours late).
from datetime import datetime  # noqa: E402
from analysis.market_hours import ET, last_closed_session  # noqa: E402
at = lambda s: datetime.fromisoformat(s).replace(tzinfo=ET)
assert last_closed_session(at("2026-11-06 17:15")) == "2026-11-06"   # Friday after the close
assert last_closed_session(at("2026-11-06 12:00")) is None           # market open: refuse
assert last_closed_session(at("2026-11-07 01:30")) == "2026-11-06"   # late Friday run lands Saturday
assert last_closed_session(at("2026-11-09 08:00")) == "2026-11-06"   # Monday before the open
assert last_closed_session(at("2026-11-27 18:00")) == "2026-11-27"   # day after Thanksgiving
assert last_closed_session(at("2026-11-26 18:00")) == "2026-11-25"   # Thanksgiving itself: market shut
print("paper trading engine: all checks passed")
