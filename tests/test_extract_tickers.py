"""Self-check: news text is matched to the right stocks.
Run: venv/bin/python tests/test_extract_tickers.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from scrapers.base_scraper import extract_tickers  # noqa: E402

W = config.WATCHLIST
assert extract_tickers("Costco shares jump after holiday sales", W) == ["COST"]     # by company name
assert extract_tickers("NVDA and $AMD lead a chip rally", W) == ["NVDA", "AMD"]     # by symbol
assert extract_tickers("Rising cost of net income hits Ms. Smith", W) == []        # word-like symbols ignored...
assert extract_tickers("Big gains for (COST) and NASDAQ: NET today", W) == ["NET", "COST"]  # ...unless written as symbols
assert extract_tickers("Intelligence and metals rally", W) == []                   # names match whole words only
assert extract_tickers("McDonald's beats estimates", W) == ["MCD"]
print("ticker matching: all checks passed")
