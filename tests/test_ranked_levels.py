"""Self-check: a signal changed by the watchlist ranking gets that signal's stop and targets.
Run: venv/bin/python tests/test_ranked_levels.py"""

import os
import sys

os.environ.update(STOP_LOSS_ATR_MULT="2", TAKE_PROFIT_RR="2.5")  # pin, so .env can't change the numbers
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.recommender import apply_ranked_signals  # noqa: E402
from analysis.timeframe import short_term_prediction  # noqa: E402

# Ten stocks with weak sentiment: every absolute signal is HOLD, so ranking promotes the top 30% to BUY.
results = []
for i in range(10):
    tech = {"price": 100.0, "atr": 2.0, "technical_score": 0.0}
    score = 0.1 - i * 0.02
    results.append({"ticker": f"T{i}", "composite_score": score, "technicals": tech,
                    "short_term": short_term_prediction(score, tech, f"T{i}")})
assert results[0]["short_term"]["take_profit_1"] == 102.0  # HOLD level before ranking: target 1 ATR up

apply_ranked_signals(results)
top = results[0]["short_term"]
assert top["signal"] == "STRONG BUY", top["signal"]
assert (top["stop_loss"], top["take_profit_1"]) == (96.0, 110.0), top  # stop 2 ATR below, target 2.5x that above
assert top["take_profit_1"] - 100 > 100 - top["stop_loss"]              # the target is now further than the stop
print("ranked signal levels: all checks passed")
