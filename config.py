"""
config.py — Central configuration for Stock Sentiment Analyzer
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── API Keys ────────────────────────────────────────────────────────────────

REDDIT_CLIENT_ID     = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT    = os.getenv("REDDIT_USER_AGENT", "StockSentimentBot/1.0")
NEWS_API_KEY         = os.getenv("NEWS_API_KEY", "")

# ─── App ─────────────────────────────────────────────────────────────────────

FLASK_PORT        = int(os.getenv("FLASK_PORT", 5000))

# CACHE_TTL_MINUTES=0 means "always re-scrape on every run"
# Set to 30+ to cache between runs (saves API quota)
CACHE_TTL_MINUTES = int(os.getenv("CACHE_TTL_MINUTES", 0))

# Owner password for actions that change data: saving or deleting holdings and
# forcing a fresh scrape. Leave blank on your own machine; set it on any public
# deployment (e.g. in Render's Environment settings).
ADMIN_PASSWORD       = os.getenv("ADMIN_PASSWORD", "")
# While a password is set, scraped results are reused for at least this many
# minutes, so visitors' page loads can't trigger a new scrape every time.
PUBLIC_CACHE_MINUTES = int(os.getenv("PUBLIC_CACHE_MINUTES", 30))

# Postgres connection string (e.g. from Neon). When set, portfolio holdings and
# the daily sentiment history are stored there, so they survive restarts on
# hosts that wipe local files. Leave blank to keep everything in local SQLite.
DATABASE_URL         = os.getenv("DATABASE_URL", "").strip()

USE_FINBERT       = os.getenv("USE_FINBERT", "false").lower() == "true"
MAX_POSTS         = int(os.getenv("MAX_POSTS_PER_SOURCE", 25))
MIN_TRACTION      = float(os.getenv("MIN_TRACTION_SCORE", 0.05))

# ─── Tracked Tickers ─────────────────────────────────────────────────────────

# Symbol → the name news uses for the company. The name drives the Google News /
# NewsAPI searches and matching headlines that never print the symbol.
# SNAP is left out: its news is swamped by the food-stamp program of the same name.
COMPANIES = {
    # big tech and chips
    "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Google", "AMZN": "Amazon",
    "NVDA": "Nvidia", "TSLA": "Tesla", "META": "Meta", "AMD": "AMD",
    "AVGO": "Broadcom", "ORCL": "Oracle", "CRM": "Salesforce", "ADBE": "Adobe",
    "INTC": "Intel", "QCOM": "Qualcomm", "MU": "Micron", "NFLX": "Netflix",
    "IBM": "IBM", "TSM": "TSMC", "SMCI": "Super Micro",
    # software, internet and fintech
    "PLTR": "Palantir", "SOFI": "SoFi", "COIN": "Coinbase", "RBLX": "Roblox",
    "UBER": "Uber", "NET": "Cloudflare", "CRWD": "CrowdStrike", "DKNG": "DraftKings",
    "SHOP": "Shopify", "PANW": "Palo Alto Networks", "SNOW": "Snowflake",
    "DDOG": "Datadog", "HOOD": "Robinhood", "RDDT": "Reddit", "ABNB": "Airbnb",
    "PYPL": "PayPal", "AFRM": "Affirm", "UPST": "Upstart", "IONQ": "IonQ",
    # retail favorites
    "GME": "GameStop", "AMC": "AMC Entertainment", "RIVN": "Rivian", "LCID": "Lucid",
    "NIO": "Nio", "RKLB": "Rocket Lab", "MARA": "MARA Holdings", "CVNA": "Carvana",
    # banks and payments
    "JPM": "JPMorgan", "BAC": "Bank of America", "GS": "Goldman Sachs",
    "MS": "Morgan Stanley", "WFC": "Wells Fargo", "AXP": "American Express",
    "MA": "Mastercard",
    # consumer
    "WMT": "Walmart", "COST": "Costco", "HD": "Home Depot", "NKE": "Nike",
    "SBUX": "Starbucks", "MCD": "McDonald", "DIS": "Disney", "LULU": "Lululemon",
    "KO": "Coca-Cola", "PEP": "PepsiCo",
    # health
    "LLY": "Eli Lilly", "NVO": "Novo Nordisk", "PFE": "Pfizer", "MRNA": "Moderna",
    "UNH": "UnitedHealth", "ABBV": "AbbVie",
    # energy, industrial, China
    "XOM": "Exxon", "CVX": "Chevron", "BA": "Boeing", "LMT": "Lockheed Martin",
    "GE": "GE Aerospace", "CAT": "Caterpillar", "BABA": "Alibaba", "PDD": "PDD Holdings",
}
WATCHLIST = list(COMPANIES)

# Symbols that are also everyday words or abbreviations ("cost", "net", "Ms.").
# In news text these only count when written $COST, (COST) or NASDAQ: COST.
WORD_TICKERS = {"NET", "COIN", "SNOW", "HOOD", "SHOP", "COST", "MS", "MA", "BA",
                "GE", "DIS", "KO", "PEP", "CAT", "HD"}

# ─── Reddit Sources ───────────────────────────────────────────────────────────

REDDIT_SUBREDDITS = [
    "wallstreetbets",
    "stocks",
    "investing",
    "StockMarket",
    "options",
    "pennystocks",
    "ValueInvesting",
]

REDDIT_SORT  = "hot"
REDDIT_TIME  = "day"
REDDIT_LIMIT = MAX_POSTS

# ─── News Sources (RSS) ───────────────────────────────────────────────────────

RSS_FEEDS = {
    "MarketWatch":       "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "CNBC Markets":      "https://www.cnbc.com/id/15839069/device/rss/rss.html",
    "Yahoo Finance":     "https://feeds.finance.yahoo.com/rss/2.0/headline?s=" + ",".join(WATCHLIST) + "&region=US&lang=en-US",
    "Seeking Alpha":     "https://seekingalpha.com/market_currents.xml",
    "Investing.com":     "https://www.investing.com/rss/news_25.rss",
}

# ─── Sentiment Thresholds ─────────────────────────────────────────────────────

SENTIMENT_BUY   =  0.20
SENTIMENT_AVOID = -0.20

# ─── Scoring Weights ─────────────────────────────────────────────────────────

WEIGHT_REDDIT_UPVOTES  = 0.4
WEIGHT_REDDIT_COMMENTS = 0.3
WEIGHT_NEWS_RECENCY    = 0.3

# ─── Portfolio / Risk Settings ────────────────────────────────────────────────

PORTFOLIO_SIZE     = float(os.getenv("PORTFOLIO_SIZE", 10000))
# Paper-trading after-tax estimate: % tax on net short-term realized gains each year.
PAPER_TAX_RATE     = float(os.getenv("PAPER_TAX_RATE", 25))
RISK_PER_TRADE_PCT = float(os.getenv("RISK_PER_TRADE_PCT", 2.0))
MAX_POSITION_PCT   = float(os.getenv("MAX_POSITION_PCT", 10.0))
STOP_LOSS_ATR_MULT = float(os.getenv("STOP_LOSS_ATR_MULT", 2.0))
TAKE_PROFIT_RR     = float(os.getenv("TAKE_PROFIT_RR", 2.5))

# ─── Conviction Thresholds ────────────────────────────────────────────────────

CONVICTION_5_STAR = 0.55
CONVICTION_4_STAR = 0.40
CONVICTION_3_STAR = 0.25
CONVICTION_2_STAR = 0.10

# ─── Timeframe Settings ───────────────────────────────────────────────────────
# Short-term: 1–10 days  (driven by sentiment + price momentum)
# Long-term:  1–12 months (driven by fundamentals + trend)

SHORT_TERM_DAYS = 10
LONG_TERM_DAYS  = 180

# Weights for blending sentiment vs fundamentals per timeframe
SHORT_WEIGHT_SENTIMENT    = 0.70   # sentiment dominates short-term
SHORT_WEIGHT_FUNDAMENTAL  = 0.30
LONG_WEIGHT_SENTIMENT     = 0.25   # fundamentals dominate long-term
LONG_WEIGHT_FUNDAMENTAL   = 0.75
