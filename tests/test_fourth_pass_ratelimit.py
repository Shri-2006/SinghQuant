"""
Fourth pass F-04 / F-05: request timeouts and shared, shutdown-aware rate
limiting (scenarios 24-27, 30 of the assignment).

The HTTP tests use a local server on 127.0.0.1: no external service is ever
contacted, no credential is real.
"""
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from core.ratelimit import (RateLimiter, parse_retry_after, shared_limiter, reset_registry, credential_id,
                            ShutdownRequested)
from core.resilience import classify_exception, RATE_LIMITED, TIMEOUT


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


# --------------------------------------------------------------------------- limiter
def test_sliding_window_never_exceeds_the_rate():
    clk = FakeClock()
    lim = RateLimiter("polygon", 5, clock=clk, sleep=clk.sleep)
    times = []
    for _ in range(12):
        assert lim.acquire()
        times.append(clk.t)
    for i in range(len(times)):
        window = [t for t in times if times[i] <= t < times[i] + 60]
        assert len(window) <= 5
    assert times[5] - times[0] >= 60 and times[10] - times[5] >= 60


def test_retry_after_pauses_every_caller_and_is_capped():
    clk = FakeClock()
    lim = RateLimiter("alpaca", 1000, clock=clk, sleep=clk.sleep, cooldown=60, cooldown_max=300)
    assert lim.penalize(42) == 42
    start = clk.t
    assert lim.acquire()
    assert clk.t - start >= 42
    assert lim.penalize(10_000) == 300                  # a hostile Retry-After is capped


def test_repeated_429_without_retry_after_escalates_then_resets():
    clk = FakeClock()
    lim = RateLimiter("polygon", 1000, clock=clk, sleep=clk.sleep, cooldown=60, cooldown_max=300)
    assert [lim.penalize(None) for _ in range(5)] == [60, 120, 240, 300, 300]
    lim.success()
    assert lim.penalize(None) == 60


@pytest.mark.parametrize("value,expected", [
    ("30", 30.0), ("0", 0.0), (" 7 ", 7.0), (None, None), ("", None), ("-5", None), ("nan", None),
    ("inf", None), ("abc", None), ("999999", None),
])
def test_parse_retry_after(value, expected):
    assert parse_retry_after(value) == expected


def test_parse_retry_after_http_date():
    now = datetime(2026, 12, 18, 17, 0, tzinfo=timezone.utc)
    assert parse_retry_after(format_datetime(now + timedelta(seconds=90), usegmt=True), now=now) == pytest.approx(90)
    assert parse_retry_after(format_datetime(now - timedelta(seconds=90), usegmt=True), now=now) is None


def test_shutdown_ends_a_rate_limit_wait_promptly():
    lim = RateLimiter("polygon", 1000)
    lim.penalize(300)                                    # a five-minute cooldown, real clock
    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    t0 = time.monotonic()
    assert lim.acquire(stop) is False
    assert time.monotonic() - t0 < 2.0


def test_process_wide_shutdown_event_is_used_by_default():
    from core import ratelimit
    lim = RateLimiter("polygon", 1000)
    lim.penalize(300)
    stop = threading.Event()
    stop.set()
    ratelimit.set_shutdown_event(stop)
    try:
        assert lim.acquire() is False
    finally:
        ratelimit.set_shutdown_event(None)


def test_limiter_is_shared_per_provider_and_credential_only():
    reset_registry()
    a = shared_limiter("polygon", "key-A", 5)
    assert shared_limiter("polygon", "key-A", 5) is a           # stable and risky1 on one key share it
    assert shared_limiter("polygon", "key-B", 5) is not a
    assert shared_limiter("alpaca", "key-A", 150) is not a
    assert "key-A" not in credential_id("key-A") and len(credential_id("key-A")) == 12
    reset_registry()


def test_limiter_is_thread_safe():
    clk_lock = threading.Lock()
    lim = RateLimiter("alpaca", 50)
    taken = []

    def worker():
        for _ in range(5):
            if lim.acquire(max_wait=0):
                with clk_lock:
                    taken.append(1)
    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(taken) == 50                              # exactly the window, never more


# --------------------------------------------------------------------------- local HTTP server
class _Server:
    def __init__(self):
        self.hits = []
        self.mode = {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.hits.append(self.path)
                m = outer.mode.get("kind", "ok")
                if m == "slow":
                    time.sleep(outer.mode.get("delay", 3))
                if m == "429":
                    body = json.dumps({"status": "ERROR", "error": "You've exceeded the maximum requests per "
                                                                    "minute, please wait or upgrade"}).encode()
                    self.send_response(429)
                    if outer.mode.get("retry_after") is not None:
                        self.send_header("Retry-After", str(outer.mode["retry_after"]))
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps({"timestamp": "2026-12-18T12:00:00-05:00", "is_open": True,
                                   "next_open": "2026-12-21T09:30:00-05:00",
                                   "next_close": "2026-12-18T16:00:00-05:00",
                                   "results": [], "status": "OK", "resultsCount": 0}).encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = _Server()
    yield s
    s.close()


def _alpaca(server, limiter, timeout=(1.0, 0.5), stop_event=None):
    import alpaca_trade_api as tradeapi
    from paper_trading.alpaca_paper import harden_client
    api = tradeapi.REST("TEST-KEY", "TEST-SECRET", server.url)
    harden_client(api, "TEST-KEY", stop_event=stop_event, limiter=limiter)
    api._session.default_timeout = timeout
    return api


def test_alpaca_sdk_alone_sends_no_timeout():
    """Evidence for F-04: the stock SDK session would wait for ever on a stalled read."""
    import alpaca_trade_api as tradeapi
    api = tradeapi.REST("TEST-KEY", "TEST-SECRET", "http://127.0.0.1:9")
    sent = {}

    def capture(method, url, **kw):
        sent.update(kw)
        raise requests.ConnectionError("captured")
    api._session.request = capture
    api._retry = 0
    with pytest.raises(requests.ConnectionError):
        api.get_clock()
    assert "timeout" not in sent


def test_alpaca_stalled_read_times_out(server):
    server.mode = {"kind": "slow", "delay": 3}
    api = _alpaca(server, RateLimiter("alpaca", 1000))
    t0 = time.monotonic()
    with pytest.raises(requests.exceptions.ReadTimeout) as e:
        api.get_clock()
    assert time.monotonic() - t0 < 2.0
    assert classify_exception(e.value) == TIMEOUT


def test_alpaca_429_is_not_retried_by_the_sdk_and_pauses_the_key(server):
    server.mode = {"kind": "429", "retry_after": 7}
    lim = RateLimiter("alpaca", 1000)
    api = _alpaca(server, lim)
    t0 = time.monotonic()
    with pytest.raises(Exception) as e:
        api.get_clock()
    assert time.monotonic() - t0 < 1.5                   # no blocking 3 s SDK sleeps
    assert len(server.hits) == 1                         # no SDK retry
    assert classify_exception(e.value) == RATE_LIMITED
    assert 6.0 < lim.cooling_down() <= 7.0               # Retry-After honoured for every caller


def test_alpaca_request_not_sent_once_shutdown_is_requested(server):
    lim = RateLimiter("alpaca", 1000)
    lim.penalize(300)
    stop = threading.Event()
    stop.set()
    api = _alpaca(server, lim, stop_event=stop)
    with pytest.raises(ShutdownRequested):
        api.get_clock()
    assert server.hits == []


def test_alpaca_success_through_the_guarded_session(server):
    api = _alpaca(server, RateLimiter("alpaca", 1000))
    assert api.get_clock().is_open is True


def test_harden_client_refuses_unknown_sdk_internals():
    from paper_trading.alpaca_paper import harden_client

    class Weird:
        pass
    with pytest.raises(RuntimeError):
        harden_client(Weird(), "k")


# --------------------------------------------------------------------------- Polygon
def test_polygon_client_alone_applies_no_timeout():
    """Evidence for F-04: polygon-api-client builds a Timeout but never passes it to its pool or requests."""
    from polygon import RESTClient
    c = RESTClient(api_key="TEST", connect_timeout=1, read_timeout=1)
    assert c.client.connection_pool_kw.get("timeout") is None


def _polygon(server, limiter):
    from polygon import RESTClient
    from data.polygon_fetcher import _limited_pool
    c = RESTClient(api_key="TEST", base=server.url, retries=0)
    c.client = _limited_pool(limiter, c.headers)
    return c


def test_polygon_pool_has_real_timeouts(server):
    from urllib3.exceptions import MaxRetryError, ReadTimeoutError
    import urllib3
    server.mode = {"kind": "slow", "delay": 3}
    c = _polygon(server, RateLimiter("polygon", 1000))
    c.client.connection_pool_kw["timeout"] = urllib3.Timeout(connect=1, read=0.5)
    t0 = time.monotonic()
    with pytest.raises((MaxRetryError, ReadTimeoutError)) as e:
        c.get_aggs("SPY", 1, "day", "2026-01-01", "2026-12-18")
    assert time.monotonic() - t0 < 2.5                   # one read retry at most
    assert classify_exception(e.value) == TIMEOUT


def test_polygon_429_is_not_retried_and_pauses_the_key(server):
    from polygon.exceptions import BadResponse
    server.mode = {"kind": "429", "retry_after": 20}
    lim = RateLimiter("polygon", 1000)
    c = _polygon(server, lim)
    with pytest.raises(BadResponse) as e:
        c.get_aggs("SPY", 1, "day", "2026-01-01", "2026-12-18")
    assert len(server.hits) == 1                         # urllib3 used to retry it 3 times at once
    assert classify_exception(e.value) == RATE_LIMITED
    assert 19.0 < lim.cooling_down() <= 20.0


def test_polygon_get_client_is_cached_and_hardened(monkeypatch):
    from data import polygon_fetcher
    monkeypatch.setattr(polygon_fetcher, "_CLIENTS", {})
    a = polygon_fetcher.get_client("TEST-KEY-1")
    assert polygon_fetcher.get_client("TEST-KEY-1") is a
    assert polygon_fetcher.get_client("TEST-KEY-2") is not a
    assert a.client.connection_pool_kw.get("timeout") is not None
