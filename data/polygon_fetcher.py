import os
import threading
import time
import pandas as pd
from datetime import datetime, timedelta
from core.config import (POLYGON_API_KEY, POLYGON_API_KEY_RISKY1, POLYGON_API_KEY_RISKY2,
                         MARKET_DATA_CONNECT_TIMEOUT_SECONDS, MARKET_DATA_READ_TIMEOUT_SECONDS,
                         POLYGON_REQUESTS_PER_MINUTE)
from core import ratelimit
from core.ratelimit import (shared_limiter, parse_retry_after, ShutdownRequested, RateLimitWaitExceeded,
                            MAX_SINGLE_WAIT_SECONDS)

_CLIENTS = {}
_CLIENTS_LOCK = threading.Lock()
_LAST_REPLY = threading.local()      # HTTP status of this thread's latest Polygon reply


class MarketDataHTTPError(Exception):
    """
    A Polygon reply other than 200, with its HTTP status (review R7). The SDK's
    BadResponse keeps only the body, so a 502 behind an HTML page, a 401 and a
    malformed request were told apart only by guessing from text; with the
    status, core.resilience classifies 429 / 5xx / 401 / 403 exactly.
    """

    def __init__(self, status_code, body):
        self.status_code = status_code
        text = " ".join(str(body).split())
        super().__init__(f"market data HTTP {status_code}: {text[:200]}")


def last_reply_status():
    return getattr(_LAST_REPLY, "status", None)


def _limited_pool(limiter, headers):
    """
    urllib3 PoolManager for the Polygon client (fourth pass F-04, F-05).

    polygon-api-client 1.16.3 builds urllib3.Timeout(connect, read) but never
    passes it to a request (verified in polygon/rest/base.py), so a stalled
    read blocked the strategy thread with no timeout at all. It also retried
    413/429/5xx immediately (backoff 0.1 s), turning one 429 into four.

    This pool applies real timeouts, retries only connection-level failures
    once (a GET is idempotent), never retries an HTTP status, and passes every
    request through the limiter shared by all callers of the same key; a 429
    pauses them all (Retry-After honoured).
    """
    import certifi
    import urllib3
    from urllib3.util.retry import Retry

    class LimitedPoolManager(urllib3.PoolManager):
        def urlopen(self, method, url, redirect=True, **kw):
            if not limiter.acquire(max_wait=MAX_SINGLE_WAIT_SECONDS):
                if ratelimit._SHUTDOWN is not None and ratelimit._SHUTDOWN.is_set():
                    raise ShutdownRequested(f"{method} market data request not sent: shutdown requested")
                raise RateLimitWaitExceeded(f"{method} market data request not sent: rate-limit wait would "
                                            f"exceed {MAX_SINGLE_WAIT_SECONDS:.0f}s")
            _LAST_REPLY.status = None
            resp = super().urlopen(method, url, redirect=redirect, **kw)
            _LAST_REPLY.status = resp.status
            if resp.status == 429:
                limiter.penalize(parse_retry_after(resp.headers.get("Retry-After")))
            elif resp.status < 400:
                limiter.success()
            return resp

    return LimitedPoolManager(
        num_pools=10, headers=headers, ca_certs=certifi.where(), cert_reqs="CERT_REQUIRED",
        timeout=urllib3.Timeout(connect=MARKET_DATA_CONNECT_TIMEOUT_SECONDS, read=MARKET_DATA_READ_TIMEOUT_SECONDS),
        retries=Retry(total=1, connect=1, read=1, status=0, other=0, status_forcelist=(),
                      backoff_factor=0.5, raise_on_status=False, respect_retry_after_header=False))


def get_client(api_key=None):
    """
    Returns the Polygon client for an API key: ONE per key per process (it was
    rebuilt on every call), with request timeouts and the shared rate limiter.
    """
    from polygon import RESTClient  # lazy: importing this module must not need a key
    key = api_key or POLYGON_API_KEY
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(key)
        if client is None:
            client = RESTClient(api_key=key, connect_timeout=MARKET_DATA_CONNECT_TIMEOUT_SECONDS,
                                read_timeout=MARKET_DATA_READ_TIMEOUT_SECONDS, retries=0)
            if not hasattr(client, "client") or not hasattr(client, "headers"):
                raise RuntimeError("polygon-api-client internals changed (client/headers missing): refusing to "
                                   "run without request timeouts; re-check data/polygon_fetcher.py")
            limiter = shared_limiter("polygon", key, POLYGON_REQUESTS_PER_MINUTE)
            client.client = _limited_pool(limiter, client.headers)
            _CLIENTS[key] = client
        return client


def bars_to_dataframe(bars):
    """Converts Polygon agg bars (or any objects with the same attributes) to an OHLCV DataFrame."""
    df = pd.DataFrame([{
        'timestamp': pd.to_datetime(bar.timestamp, unit='ms'),
        'open'     : bar.open,
        'high'     : bar.high,
        'low'      : bar.low,
        'close'    : bar.close,
        'volume'   : bar.volume
    } for bar in bars])
    if df.empty:
        return df
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)
    return df


def get_historical_data(ticker, start, end, timespan="day", api_key=None):
    """
    Fetches historical OHLCV data from polygon.io
    ticker: e.g. "SPY" or "AAPL" or "X:BTCUSD" for crypto
    start : start date string "YYYY-MM-DD"
    end   : end date string "YYYY-MM-DD"
    timespan: "day", "hour", or "minute"
    api_key: optional override — pass strategy-specific key to avoid rate limits
    """
    from polygon.exceptions import BadResponse
    client = get_client(api_key)
    try:
        bars = client.get_aggs(
            ticker=ticker,
            multiplier=1,
            timespan=timespan,
            from_=start,
            to=end,
            limit=50000
        )
    except BadResponse as e:
        # The SDK raises BadResponse right after this thread's request returned
        # through the pool, which recorded the reply's status (review R7).
        status = last_reply_status()
        if status is None or status == 200:
            raise
        raise MarketDataHTTPError(status, e) from e
    return bars_to_dataframe(bars)


def get_latest_bar(ticker, timespan="day", api_key=None, lookback_days=200):
    """
    Fetches the most recent `lookback_days` of bars for live trading (the
    strategies need history for rolling indicators).
    Returns a DataFrame sorted oldest -> newest, or None if empty.

    NOTE (audit issue 4.5): on Polygon's free tier the last DAILY bar is the
    previous session's close, so `df['close'].iloc[-1]` is a stale signal
    price, not a live quote.
    """
    end   = datetime.today().strftime('%Y-%m-%d')
    start = (datetime.today() - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
    df    = get_historical_data(ticker, start, end, timespan, api_key=api_key)

    if df.empty:
        print(f"Warning, No data is in df for {ticker}")
        return None
    return df


def get_multiple_tickers(tickers, start, end, timespan="day", api_key=None, delay=12):
    """
    Fetch historical data for multiple tickers with a delay between requests.
    Fourth pass F-13: a failure for one ticker no longer aborts the others (the
    caller's completeness gate decides whether the result is usable), and the
    delay ends at once when the process is shutting down.
    """
    from core.ratelimit import sleep_unless_shutdown
    data = {}
    for i, t in enumerate(tickers):
        print(f"Fetching ticker {t}...")
        try:
            df = get_historical_data(t, start, end, timespan, api_key=api_key)
        except ShutdownRequested:
            print("Shutdown requested; historical fetch abandoned")
            break
        except Exception as e:
            print(f"Warning: fetching {t} failed ({type(e).__name__}: {str(e)[:200]}); skipping")
            df = None
        if df is not None and not df.empty:
            data[t] = df
        elif df is not None:
            print(f"Warning: no data for {t}, skipping")
        if i < len(tickers) - 1 and sleep_unless_shutdown(delay):
            print("Shutdown requested; historical fetch abandoned")
            break
    return data


def is_crypto(ticker):
    """
    Checks if a ticker is a crypto pair, if it is use X: prefix for polygon
    e.g. X:BTCUSD, X:ETHUSD
    """
    return ticker.startswith("X:")


def get_latest_price(ticker, api_key=None):
    """
    Latest available close for stocks or crypto.
    BUG FIXED: previously returned `.iloc[0]`, the OLDEST bar in the window.
    """
    bar = get_latest_bar(ticker, api_key=api_key)
    if bar is None:
        return None
    return float(bar['close'].iloc[-1])
