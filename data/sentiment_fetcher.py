import time
import requests
import feedparser
from datetime import date
from textblob import TextBlob
from core.config import POLYGON_API_KEY, AUX_HTTP_TIMEOUT_SECONDS

USE_POLYGON_FALLBACK = False  # disabled — too many 429s

_polygon_client = None  # created lazily; importing this module must not need a key


def _get_polygon_client():
    # The shared, rate-limited client with timeouts (fourth pass F-05): news
    # requests count against the same per-key budget as the price bars.
    from data.polygon_fetcher import get_client
    return get_client(POLYGON_API_KEY)

# Daily cache per ticker
_sentiment_cache = {}
_cache_date = {}
# Fourth pass F-12: a FAILED lookup is remembered only briefly. It used to be
# cached as neutral 0.0 for the rest of the day, so a network blip at the first
# cycle pinned sentiment to neutral until midnight. The score itself (daily RSS
# headline polarity, 0.0 when unavailable) is unchanged.
FAILURE_RETRY_SECONDS = 15 * 60
_failed_at = {}
_clock = time.monotonic


def _parse_feed(url):
    """
    RSS with a timeout. feedparser.parse(url) does its own HTTP request with NO
    timeout, which could block a strategy thread indefinitely on a stalled
    server (F-04). The same User-Agent feedparser would send is kept.
    Raises on network errors; the caller decides what a failure means.
    """
    resp = requests.get(url, timeout=AUX_HTTP_TIMEOUT_SECONDS, headers={"User-Agent": feedparser.USER_AGENT})
    resp.raise_for_status()
    return feedparser.parse(resp.content)


def _get_sentiment_from_rss(ticker):
    """
    Fetches news from Yahoo Finance and Reuters RSS feeds.
    Yahoo Finance gives ticker-specific news.
    Reuters gives general market context.
    No API key, no rate limits, free forever.
    NOTE: feeds.reuters.com has been offline for years; feedparser returns an
    empty feed for it, so only the Yahoo feed contributes in practice.
    """
    try:
        clean_ticker = ticker.replace("X:", "")
        texts = []

        # Yahoo Finance ticker-specific RSS
        yahoo_url = f"https://finance.yahoo.com/rss/headline?s={clean_ticker}"
        try:
            yahoo_feed = _parse_feed(yahoo_url)
            for entry in yahoo_feed.entries[:10]:
                texts.append(entry.get("title", ""))
                texts.append(entry.get("summary", ""))
        except Exception:
            pass

        # Reuters general market news
        reuters_url = "https://feeds.reuters.com/reuters/businessNews"
        try:
            reuters_feed = _parse_feed(reuters_url)
            for entry in reuters_feed.entries[:5]:
                texts.append(entry.get("title", ""))
        except Exception:
            pass

        if not texts:
            return None

        scores = [TextBlob(t).sentiment.polarity for t in texts if t.strip()]
        return sum(scores) / len(scores) if scores else None

    except Exception:
        return None


def _get_sentiment_from_polygon(ticker, limit=10):
    """
    Polygon fallback — disabled by default due to rate limits.
    """
    if not USE_POLYGON_FALLBACK:
        return None
    try:
        news = _get_polygon_client().list_ticker_news(ticker, limit=limit)
        scores = []
        for article in news:
            score = TextBlob(article.title).sentiment.polarity
            scores.append(score)
        return sum(scores) / len(scores) if scores else None
    except Exception as e:
        print(f"Error, Warning the sentiment failed to fetch for {ticker}, using neutral 0.0 \n-{e}")
        return None


def get_sentiment(ticker):
    """
    Returns sentiment score for a ticker — cached once per day.
    Tries RSS first (Yahoo Finance + Reuters), falls back to Polygon.
    Returns 0.0 (neutral) if both fail.
    """
    today = date.today()

    # Return cached result if from today
    if _cache_date.get(ticker) == today and ticker in _sentiment_cache:
        return _sentiment_cache[ticker]
    failed = _failed_at.get(ticker)
    if failed is not None and _clock() - failed < FAILURE_RETRY_SECONDS:
        return 0.0                                   # recent failure: neutral, retried later

    # Try RSS first
    score = _get_sentiment_from_rss(ticker)

    # Fall back to Polygon if RSS failed
    if score is None:
        score = _get_sentiment_from_polygon(ticker)

    # Default to neutral if both failed; retried after FAILURE_RETRY_SECONDS
    if score is None:
        _failed_at[ticker] = _clock()
        return 0.0

    # Cache a real result for the day
    _failed_at.pop(ticker, None)
    _sentiment_cache[ticker] = score
    _cache_date[ticker] = today
    return score


def get_sentiment_label(score):
    """Converts numeric score to readable label"""
    if score > .1:
        return "POSITIVE"
    elif score < -.1:
        return "NEGATIVE"
    else:
        return "NEUTRAL"


def add_sentiment_to_df(df, ticker, score=None):
    """
    Adds a `sentiment` column (one constant value) to any OHLCV dataframe.

    CAVEAT (audit issue M-03): today's score is stamped onto every row. For
    live inference that is fine (one row matters). For TRAINING it means two
    years of history get today's sentiment, so the column carries no temporal
    information; models.train passes score=0.0 to keep the column neutral and
    the feature layout identical between training and inference.
    """
    if score is None:
        score = get_sentiment(ticker)
    df = df.copy()
    df['sentiment'] = score
    return df
