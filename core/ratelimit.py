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


class ShutdownRequested(Exception):
    """Raised by callers when a rate-limit wait was abandoned because the process is stopping."""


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
        waited = 0.0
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
                cool = min(self.cooldown * (2 ** (self._consecutive_429 - 1)), self.cooldown_max)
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
