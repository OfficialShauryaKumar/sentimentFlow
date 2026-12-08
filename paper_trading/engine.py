"""
paper_trading/engine.py — Automatic paper-trading agent driven by SentimentFlow signals

A simulated $10,000 account, compared against simply holding the S&P 500 (SPY).
Once per trading day (after the close) run_cycle():
  1. sells a position at its stop-loss (1 ATR below the buy price), its take-profit
     (1 ATR above), or once it has been held 5 trading days;
  2. buys the top 30% of the watchlist by news sentiment that it doesn't already hold,
     except the 30% most-shorted stocks (see analysis/street_data.py for why),
     sized by the recommender's risk-based sizing, scaled to the account's value;
  3. records the account's value and the S&P 500 benchmark for the day.
Why these rules: replaying the stored sentiment history (Oct 27 – Dec 3 2026) showed the
technical score pointing the wrong way over 5 days while news sentiment pointed the right
way, and ranking-driven sells only churned. Sentiment-only with these exits was the one
setup that made money there (+3.1% vs the S&P 500's -4.0%).
shortcut: tuned on ~25 sessions of one falling market; re-check once there's a few months more.
Long only, whole shares, no leverage. Everything is stored via database._durable(),
so it lives in Postgres on Render and in local SQLite otherwise.
"""

import math
from datetime import date, datetime, time, timedelta, timezone

import config
from analysis.market_hours import is_trading_day
from analysis.timeframe import _position_size
from database.db import _durable

START_VALUE = 10_000.0
MAX_POSITION_PCT = config.MAX_POSITION_PCT / 100
TOP_PCT = 0.30          # buy the top 30% of the watchlist by news sentiment
STOP_ATR = 1.0          # stop-loss this many ATRs below the buy price
TARGET_ATR = 1.0        # take-profit this many ATRs above
MAX_HOLD_SESSIONS = 5   # sell anything still held after this many trading days


def _sessions_held(opened_at: str, today: str) -> int:
    """Trading days after the day a position was opened, up to and including `today`."""
    d, end, n = date.fromisoformat(opened_at[:10]), date.fromisoformat(today), 0
    while d < end:
        d += timedelta(days=1)
        n += is_trading_day(datetime.combine(d, time(12)))
    return n


def _value(cash: float, positions: dict, prices: dict) -> float:
    """Cash plus positions at today's price (last known cost if a price is missing)."""
    return cash + sum(p["shares"] * prices.get(t, p["avg_cost"]) for t, p in positions.items())


def run_cycle(recs: list[dict], spy_price: float, today: str, reporting_soon=frozenset()) -> dict:
    """Trade once for `today` (YYYY-MM-DD) and record the day's value. Safe to re-run:
    a second run on the same day only refreshes the snapshot, it never trades twice.
    No new position is opened in a ticker in `reporting_soon` (earnings due in the next
    few days), since prices jump unpredictably on the report."""
    prices = {r["ticker"]: float(r["price"]) for r in recs if r.get("price")}
    now = f"{today}T{datetime.now(timezone.utc):%H:%M:%S}Z"  # trading day first, so the log reads by market day
    trades = []
    skipped_for_earnings = []
    skipped_most_shorted = []

    with _durable() as (conn, sql):
        acct = conn.execute(sql("SELECT * FROM paper_account WHERE id=1")).fetchone()
        if acct is None:
            if not spy_price:
                raise ValueError("No S&P 500 price, so the account can't be opened yet")
            conn.execute(sql("INSERT INTO paper_account (id, start_value, cash, spy_start, start_date) "
                             "VALUES (1, ?, ?, ?, ?)"), (START_VALUE, START_VALUE, spy_price, today))
            acct = conn.execute(sql("SELECT * FROM paper_account WHERE id=1")).fetchone()
        acct = dict(acct)
        cash = acct["cash"]
        positions = {p["ticker"]: dict(p) for p in conn.execute(sql("SELECT * FROM paper_positions")).fetchall()}

        def trade(ticker, action, shares, price, reason, pnl=None):
            conn.execute(sql("INSERT INTO paper_trades (created_at, ticker, action, shares, price, pnl, reason) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?)"), (now, ticker, action, shares, price, pnl, reason))
            trades.append({"ticker": ticker, "action": action, "shares": shares, "price": price, "pnl": pnl, "reason": reason})

        if acct["last_run"] != today:
            # 1. Sells
            sold = set()  # never buy back the same day: that just churns the position
            for t, p in list(positions.items()):
                price = prices.get(t)
                if not price:
                    continue  # no price today: keep holding rather than sell blind
                reason = ("Stop-loss reached" if p["stop_loss"] and price <= p["stop_loss"]
                          else "Take-profit reached" if p["take_profit"] and price >= p["take_profit"]
                          else f"Held {MAX_HOLD_SESSIONS} trading days" if _sessions_held(p["opened_at"], today) >= MAX_HOLD_SESSIONS
                          else None)
                if reason:
                    cash += p["shares"] * price
                    conn.execute(sql("DELETE FROM paper_positions WHERE ticker=?"), (t,))
                    del positions[t]
                    sold.add(t)
                    trade(t, "SELL", p["shares"], price, reason, pnl=round((price - p["avg_cost"]) * p["shares"], 2))

            # 2. Buys: the top of the watchlist by news sentiment, best first, while cash lasts
            account_value = _value(cash, positions, prices)
            ranked = sorted((r for r in recs if r["ticker"] in prices and r.get("atr") and r.get("composite_score") is not None),
                            key=lambda r: r["composite_score"], reverse=True)
            for rank, r in enumerate(ranked[:math.ceil(len(ranked) * TOP_PCT)], 1):
                t, score, price, atr = r["ticker"], r["composite_score"], prices[r["ticker"]], r["atr"]
                if t in positions or t in sold:
                    continue
                if t in reporting_soon:
                    skipped_for_earnings.append(t)
                    continue
                if (r.get("street") or {}).get("most_shorted"):
                    skipped_most_shorted.append(t)
                    continue
                stop, target = round(price - STOP_ATR * atr, 2), round(price + TARGET_ATR * atr, 2)
                sized = _position_size(price, stop, max(abs(score), 0.2)).get("dollar_amount") or 0
                budget = min(sized * account_value / config.PORTFOLIO_SIZE, account_value * MAX_POSITION_PCT, cash)
                shares = math.floor(budget / price)
                if shares < 1:
                    continue
                cash -= shares * price
                positions[t] = {"ticker": t, "shares": shares, "avg_cost": price, "stop_loss": stop,
                                "take_profit": target, "opened_at": now}
                conn.execute(sql("INSERT INTO paper_positions (ticker, shares, avg_cost, stop_loss, take_profit, opened_at) "
                                 "VALUES (?, ?, ?, ?, ?, ?)"), (t, shares, price, stop, target, now))
                trade(t, "BUY", shares, price, f"News sentiment {score:+.2f}, #{rank} of {len(ranked)}")

            conn.execute(sql("UPDATE paper_account SET cash=?, last_run=? WHERE id=1"), (cash, today))

        # 3. Daily snapshot (refreshed on every run)
        equity = round(_value(cash, positions, prices), 2)
        benchmark = round(acct["start_value"] * spy_price / acct["spy_start"], 2) if spy_price else None
        conn.execute(sql("INSERT INTO paper_daily (date, equity, cash, spy_close, benchmark) VALUES (?, ?, ?, ?, ?) "
                         "ON CONFLICT(date) DO UPDATE SET equity=excluded.equity, cash=excluded.cash, "
                         "spy_close=excluded.spy_close, benchmark=excluded.benchmark"),
                     (today, equity, round(cash, 2), spy_price, benchmark))

    return {"date": today, "traded": acct["last_run"] != today, "trades": trades,
            "skipped_for_earnings": skipped_for_earnings, "skipped_most_shorted": skipped_most_shorted,
            "equity": equity, "benchmark": benchmark, "cash": round(cash, 2), "positions": len(positions)}


def get_results() -> dict:
    """Everything the dashboard shows: account, open positions, trade log, daily values."""
    with _durable() as (conn, sql):
        acct = conn.execute(sql("SELECT * FROM paper_account WHERE id=1")).fetchone()
        if acct is None:
            return {"started": False}
        daily = [dict(r) for r in conn.execute(sql("SELECT * FROM paper_daily ORDER BY date")).fetchall()]
        positions = [dict(r) for r in conn.execute(sql("SELECT * FROM paper_positions ORDER BY opened_at")).fetchall()]
        trades = [dict(r) for r in conn.execute(sql("SELECT * FROM paper_trades ORDER BY created_at DESC LIMIT 100")).fetchall()]
        closed = [dict(r) for r in conn.execute(sql("SELECT created_at, pnl FROM paper_trades WHERE action='SELL'")).fetchall()]
    acct = dict(acct)
    last = daily[-1] if daily else {"equity": acct["start_value"], "benchmark": acct["start_value"]}
    pct = lambda v: round((v / acct["start_value"] - 1) * 100, 2) if v else None

    # Estimated tax: every trade is held under a year, so gains are short-term. Net each
    # calendar year's realized P&L (losses offset gains that year) and tax only a net gain.
    # shortcut: flat rate, no loss carry-forward between years; it's an estimate, not tax advice.
    yearly = {}
    for t in closed:
        yearly[t["created_at"][:4]] = yearly.get(t["created_at"][:4], 0) + (t["pnl"] or 0)
    est_tax = round(sum(max(0.0, g) for g in yearly.values()) * config.PAPER_TAX_RATE / 100, 2)
    after_tax = round(last["equity"] - est_tax, 2)
    return {
        "started": True,
        "start_date": acct["start_date"],
        "start_value": acct["start_value"],
        "cash": round(acct["cash"], 2),
        "equity": last["equity"],
        "benchmark": last["benchmark"],
        "return_pct": pct(last["equity"]),
        "benchmark_pct": pct(last["benchmark"]),
        "realized_pnl": round(sum(t["pnl"] or 0 for t in closed), 2),
        "tax_rate": config.PAPER_TAX_RATE,
        "est_tax": est_tax,
        "after_tax_equity": after_tax,
        "after_tax_return_pct": pct(after_tax),
        "win_rate": round(100 * sum(1 for t in closed if (t["pnl"] or 0) > 0) / len(closed)) if closed else None,
        "positions": positions,
        "trades": trades,
        "daily": daily,
    }
