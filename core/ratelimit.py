"""
Shared, shutdown-aware API rate limiting (fourth pass F-05).

Why this exists
---------------
Every strategy thread used to call the market-data and broker APIs on its own.
Provider limits are per CREDENTIAL, not per thread: Polygon's free tier allows
5 requests/minute per key, and stable + risky1 together asked for about 6.
The Polygon client then retried each 429 immediately (urllib3 backoff 0.1 s),
and the Alpaca SDK slept a fixed 3 s (ignoring Retry-After) without noticing
a shutdown request. Each 429 made the next one more likely.

One limiter is shared by every caller that uses the same (provider,
credential) pair, in this process. The credential is identified only by a
short SHA-256 prefix, which is never logged with the key itself.

Behaviour
---------
* Sliding window: at most `rate_per_minute` acquisitions in any 60 s.
* `penalize(retry_after)` after a 429 blocks every caller of that credential
  until the cooldown ends. Retry-After (seconds or an HTTP date) is honoured
  when it is sane; otherwise the cooldown doubles per consecutive 429,
  starting at RATE_LIMIT_COOLDOWN_SECONDS, capped at RATE_LIMIT_COOLDOWN_MAX_SECONDS.
* `acquire(stop_event)` waits in short chunks and returns False as soon as a
  shutdown is requested, so SIGTERM is never stuck behind a rate-limit wait.
* Clock and sleep are injectable, so tests never sleep for real.

Limits: the limiter coordinates threads in ONE process. The containers run one
process; two separately started processes using the same key are not
coordinated (documented in FOURTH_PASS_VALIDATION.md).
"""
import hashlib
import math
import threading
import time
from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from core.config import RATE_LIMIT_COOLDOWN_SECONDS, RATE_LIMIT_COOLDOWN_MAX_SECONDS

WAIT_CHUNK_SECONDS = 1.0
# Independent review R4. A thread waiting in acquire() is deliberately waiting,
# not hung: every WAIT_PROGRESS_SECONDS of waiting it runs the progress callback
# its own thread registered (set_wait_progress), which refreshes its liveness.
# A single acquire() never waits longer than MAX_SINGLE_WAIT_SECONDS (the
# longest cooldown plus one window), so this can never keep a thread that is
# stuck waiting looking alive for ever; a hang anywhere else reports nothing.
WAIT_PROGRESS_SECONDS = 60.0
MAX_SINGLE_WAIT_SECONDS = RATE_LIMIT_COOLDOWN_MAX_SECONDS + 60.0
# Repeated 429s without Retry-After double the cooldown up to the cap; the
# exponent is bounded so the doubling can never overflow (2**1024 did).
_MAX_DOUBLINGS = 30


class ShutdownRequested(Exception):
    """Raised by callers when a rate-limit wait was abandoned because the process is stopping."""


class RateLimitWaitExceeded(Exception):
    """
    Raised by callers when a request was not sent because its rate-limit wait
    would exceed MAX_SINGLE_WAIT_SECONDS. Classified like an HTTP 429 (the
    status_code attribute): the caller degrades and retries later.
    """
    status_code = 429


_LOCAL = threading.local()


def set_wait_progress(callback):
    """
    Registers `callback(limiter)` for the CALLING thread only (None clears it).
    acquire() runs it about every WAIT_PROGRESS_SECONDS while this thread waits.
    Strategy threads use it to keep their own liveness heartbeat fresh during a
    long planned wait (review R4); no other thread can refresh it for them.
    """
    _LOCAL.progress = callback


def _report_progress(limiter):
    callback = getattr(_LOCAL, "progress", None)
    if callback is not None:
        callback(limiter)


# The process-wide shutdown event (run.py registers its stop event here), used
# by acquire() when the caller passes none: a data fetch deep inside a strategy
# cycle still stops waiting the moment SIGTERM arrives.
_SHUTDOWN = None


def set_shutdown_event(event):
    global _SHUTDOWN
    _SHUTDOWN = event


def sleep_unless_shutdown(seconds):
    """Sleeps up to `seconds`; returns True (early) if the process is shutting down."""
    ev = _SHUTDOWN
    if ev is None:
        time.sleep(seconds)
        return False
    return ev.wait(seconds)


def credential_id(credential):
    """Short, non-reversible identifier of a credential (never the credential itself)."""
    if not credential:
        return "anonymous"
    return hashlib.sha256(str(credential).encode("utf-8")).hexdigest()[:12]


def parse_retry_after(value, now=None):
    """
    Seconds to wait from a Retry-After header value, or None when absent or
    unusable. Accepts delta-seconds ("30") and HTTP dates. Negative, NaN,
    infinite or absurd (> 1 day) values are rejected (None), so a hostile or
    broken header cannot stall the process for ever.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        secs = float(text)
    except ValueError:
        try:
            when = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        now = now if now is not None else datetime.now(timezone.utc)
        secs = (when - now).total_seconds()
    if not math.isfinite(secs) or secs < 0 or secs > 86400:
        return None
    return secs


class RateLimiter:
    def __init__(self, provider, rate_per_minute, clock=None, sleep=None,
                 cooldown=RATE_LIMIT_COOLDOWN_SECONDS, cooldown_max=RATE_LIMIT_COOLDOWN_MAX_SECONDS):
        self.provider = provider
        self.rate = max(1, int(rate_per_minute))
        self.window = 60.0
        self.clock = clock or time.monotonic
        self._sleep = sleep
        self.cooldown = float(cooldown)
        self.cooldown_max = float(cooldown_max)
        self._lock = threading.Lock()
        self._stamps = deque()
        self._blocked_until = 0.0
        self._consecutive_429 = 0
        self.penalties = 0          # observability: 429s seen
        self.waited_seconds = 0.0   # observability: total time callers waited

    # -- state ---------------------------------------------------------------
    def _wait_needed(self, now):
        while self._stamps and now - self._stamps[0] >= self.window:
            self._stamps.popleft()
        wait = max(0.0, self._blocked_until - now)
        if len(self._stamps) >= self.rate:
            wait = max(wait, self._stamps[0] + self.window - now)
        return wait

    def cooling_down(self):
        with self._lock:
            return max(0.0, self._blocked_until - self.clock())

    # -- API -----------------------------------------------------------------
    def acquire(self, stop_event=None, max_wait=None):
        """
        Takes one request slot, waiting if needed. Returns True when the slot
        is taken; False if a shutdown was requested (or max_wait would be
        exceeded) first. Never holds the lock while waiting.
        """
        stop_event = stop_event if stop_event is not None else _SHUTDOWN
        waited = since_progress = 0.0
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            with self._lock:
                now = self.clock()
                wait = self._wait_needed(now)
                if wait <= 0:
                    self._stamps.append(now)
                    self.waited_seconds += waited
                    return True
            if max_wait is not None and waited + wait > max_wait:
                self.waited_seconds += waited
                return False
            chunk = min(wait, WAIT_CHUNK_SECONDS)
            if self._sleep is not None:
                self._sleep(chunk)
            elif stop_event is not None:
                if stop_event.wait(chunk):
                    return False
            else:
                time.sleep(chunk)
            waited += chunk
            since_progress += chunk
            if since_progress >= WAIT_PROGRESS_SECONDS:
                since_progress = 0.0
                _report_progress(self)

    def penalize(self, retry_after=None):
        """
        Records a 429. Blocks all callers of this credential until the cooldown
        ends. Returns the cooldown applied (seconds).
        """
        with self._lock:
            self._consecutive_429 += 1
            self.penalties += 1
            if retry_after is not None and math.isfinite(retry_after) and retry_after >= 0:
                cool = min(float(retry_after), self.cooldown_max)
            else:
                doublings = min(self._consecutive_429 - 1, _MAX_DOUBLINGS)
                cool = min(self.cooldown * (2.0 ** doublings), self.cooldown_max)
            self._blocked_until = max(self._blocked_until, self.clock() + cool)
            return cool

    def success(self):
        with self._lock:
            self._consecutive_429 = 0


_REGISTRY = {}
_REGISTRY_LOCK = threading.Lock()


def shared_limiter(provider, credential, rate_per_minute, clock=None, sleep=None):
    """
    The process-wide limiter for (provider, credential). Callers using the same
    key share one budget, whichever strategy thread they run in.
    """
    key = (provider, credential_id(credential))
    with _REGISTRY_LOCK:
        lim = _REGISTRY.get(key)
        if lim is None:
            lim = RateLimiter(provider, rate_per_minute, clock=clock, sleep=sleep)
            _REGISTRY[key] = lim
        return lim


def reset_registry():
    """Tests only: forget every shared limiter."""
    with _REGISTRY_LOCK:
        _REGISTRY.clear()
