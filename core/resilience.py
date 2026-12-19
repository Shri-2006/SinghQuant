"""
External-dependency failure handling (fourth pass, F-01 / F-02).

The December 18 incident: a household DNS outage made every broker call
raise. The broker probe at the top of each cycle (`api.get_clock()`) was not
guarded, so the exception escaped the cycle, the run loop slept 60 s WITHOUT
writing a heartbeat, and after WATCHDOG_HANG_SECONDS the supervisor declared
the (perfectly responsive) thread hung and exited the process, three times,
until Docker's restart allowance was spent.

This module lets the engine tell apart:

  * an EXTERNAL dependency failure (DNS, connection refused/reset, timeouts,
    HTTP 429 / 5xx / 408, authentication refused): the thread is healthy and
    must stay up in a recoverable DEGRADED state, retry with bounded,
    jittered backoff, keep its liveness heartbeat fresh, and keep NEW entries
    disabled until broker state has been reconciled again;
  * an INTERNAL fault (a programming error, corrupted data): it is NOT
    classified here, so the run loop refreshes no liveness heartbeat and the
    watchdog still detects it (and a genuinely hung thread writes nothing).

Nothing here hides an error: every failure is counted, the first one of an
episode is logged in full, repeats are summarised at most every
OUTAGE_LOG_REPEAT_SECONDS, and recovery is logged with the outage duration.
"""
import errno
import json
import math
import random
import socket
import sqlite3
import time
from datetime import datetime, timezone

# Category names (also used in heartbeats and logs).
NETWORK = "network"            # DNS, refused/reset connection, unreachable network
TIMEOUT = "timeout"            # connect/read timeout, HTTP 408
RATE_LIMITED = "rate_limited"  # HTTP 429 or a provider's "too many requests" body
SERVER_ERROR = "server_error"  # HTTP 5xx
AUTH = "auth"                  # HTTP 401/403 on a probe: credentials refused (restarting cannot fix it)
STORAGE_BUSY = "storage_busy"  # SQLite "database is locked" / "busy" past the busy timeout

EXTERNAL_CATEGORIES = (NETWORK, TIMEOUT, RATE_LIMITED, SERVER_ERROR, AUTH, STORAGE_BUSY)

_NETWORK_ERRNOS = {getattr(errno, n) for n in ("ENETUNREACH", "EHOSTUNREACH", "ECONNREFUSED", "ECONNRESET",
                                               "ECONNABORTED", "ETIMEDOUT", "ENETDOWN", "EHOSTDOWN", "EPIPE")
                   if hasattr(errno, n)}
_RATE_LIMIT_TEXT = ("too many 429", "exceeded the maximum requests", "too many requests", "rate limit")
_SERVER_TEXT = ("too many 500", "too many 502", "too many 503", "too many 504", "too many 499")
# SDKs sometimes re-raise transport failures as plain exceptions that keep only the text.
_NETWORK_TEXT = ("temporary failure in name resolution", "name or service not known", "failed to resolve",
                 "nodename nor servname", "connection refused", "connection reset", "connection aborted",
                 "network is unreachable", "no route to host", "remote end closed connection")
_TIMEOUT_TEXT = ("timed out", "timeout")
# Built-in types that always mean a fault in THIS process (review R7). Their text is
# never keyword-matched ("KeyError('timeout')" is a missing key, not a timeout), and one
# that is the exception being handled is internal even when it was raised while
# handling an external error: the watchdog must still see it.
_PROGRAMMING_ERRORS = (LookupError, AttributeError, TypeError, NameError, AssertionError, ArithmeticError,
                       ImportError, NotImplementedError, RecursionError, SyntaxError)
# urllib3 2.x: NewConnectionError (and NameResolutionError) subclass ConnectTimeoutError,
# so these names must be tested BEFORE the timeout check or a DNS failure reads as a timeout.
_CONNECT_FAILURE_NAMES = {"NameResolutionError", "NewConnectionError"}


def http_status(exc):
    """HTTP status carried by an exception (alpaca APIError, requests HTTPError, fakes), or None."""
    for getter in (lambda e: e.status_code, lambda e: e.response.status_code, lambda e: e.status):
        try:
            code = getter(exc)
        except Exception:
            continue
        if isinstance(code, int) and 100 <= code < 600:
            return code
    return None


def _chain(exc, limit=8):
    """The exception, its causes/contexts and urllib3 MaxRetryError.reason, without cycles."""
    seen, out, todo = set(), [], [exc]
    while todo and len(out) < limit:
        e = todo.pop(0)
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        out.append(e)
        reason = getattr(e, "reason", None)
        if isinstance(reason, BaseException):
            todo.append(reason)
        todo.extend([e.__cause__, e.__context__])
        for a in getattr(e, "args", ())[:2]:
            if isinstance(a, BaseException):
                todo.append(a)
    return out


def _is_json(text):
    text = text.strip()
    if not text.startswith(("{", "[")):
        return False
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _is_opaque_provider_error(e):
    """
    polygon-api-client 1.16.3 raises BadResponse(body) for every non-200 reply and
    drops the HTTP status. Polygon itself always answers in JSON; an HTML, plain-text
    or empty body is a proxy, CDN, load balancer or captive portal reporting that the
    service could not be reached ("<html>502 Bad Gateway</html>", review R7). That is
    an external failure, like a non-JSON body seen by requests (see below).
    """
    t = type(e)
    return t.__name__ == "BadResponse" and t.__module__.startswith("polygon") and not _is_json(str(e))


def _is_timeout(e):
    names = {c.__name__ for c in type(e).__mro__}
    return bool(isinstance(e, (socket.timeout, TimeoutError)) or
                names & {"Timeout", "ReadTimeout", "ConnectTimeout", "ReadTimeoutError", "ConnectTimeoutError",
                         "TimeoutError"})


def _is_network(e):
    names = {c.__name__ for c in type(e).__mro__}
    if names & {"NameResolutionError", "NewConnectionError", "ProtocolError", "MaxRetryError", "ProxyError",
                "SSLError", "ChunkedEncodingError", "ContentDecodingError", "IncompleteRead"}:
        return True
    if isinstance(e, (socket.gaierror, ConnectionError)):
        return True
    if "ConnectionError" in names and "requests" in type(e).__module__:
        return True
    return isinstance(e, OSError) and getattr(e, "errno", None) in _NETWORK_ERRNOS


def classify_exception(exc):
    """
    Returns one of EXTERNAL_CATEGORIES when `exc` is a failure of an external
    dependency (the caller is healthy and should degrade and retry), or None
    when it is not recognisably external (treat it as an internal fault).
    """
    if exc is None or isinstance(exc, (KeyboardInterrupt, SystemExit, MemoryError) + _PROGRAMMING_ERRORS):
        return None
    chain = _chain(exc)
    for e in chain:                         # an explicit HTTP status is the strongest evidence
        code = http_status(e)
        if code is None:
            continue
        if code == 429:
            return RATE_LIMITED
        if code == 408:
            return TIMEOUT
        if 500 <= code < 600:
            return SERVER_ERROR
        if code in (401, 403):
            return AUTH
    for e in chain:
        if isinstance(e, _PROGRAMMING_ERRORS):
            continue
        text = str(e).lower()
        names = {c.__name__ for c in type(e).__mro__}
        if any(t in text for t in _RATE_LIMIT_TEXT):
            return RATE_LIMITED
        if any(t in text for t in _SERVER_TEXT):
            return SERVER_ERROR
        if _is_opaque_provider_error(e):
            return SERVER_ERROR
        if names & _CONNECT_FAILURE_NAMES or isinstance(e, socket.gaierror):
            return NETWORK
        if "RequestException" in names and "JSONDecodeError" in names:
            # requests' Response.json() failed: the service (or something in front of it:
            # a captive portal, an ISP DNS-redirect page, a proxy error page) answered
            # with a body that is not JSON. External, never a bug in this process. A
            # local json.JSONDecodeError (no RequestException) is still a fault.
            return SERVER_ERROR
        if isinstance(e, sqlite3.OperationalError):
            return STORAGE_BUSY if ("locked" in text or "busy" in text) else None
        if _is_timeout(e):
            return TIMEOUT
    for e in chain:
        if _is_network(e):
            return NETWORK
    for e in chain:                         # last resort: transport failures that kept only their text
        if isinstance(e, _PROGRAMMING_ERRORS):
            continue
        text = str(e).lower()
        if any(t in text for t in _NETWORK_TEXT):
            return NETWORK
        if any(t in text for t in _TIMEOUT_TEXT):
            return TIMEOUT
    return None


def is_external(exc):
    return classify_exception(exc) is not None


def short_error(exc, limit=240):
    """One-line, bounded description of an exception for logs and heartbeats."""
    text = " ".join(str(exc).split())
    text = f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _fmt_duration(seconds):
    seconds = max(0, int(seconds))
    if seconds < 120:
        return f"{seconds}s"
    if seconds < 7200:
        return f"{seconds // 60}m"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _print(message):
    """print looked up at call time (so stdout redirection and test capture see it)."""
    print(message)


class ServiceHealth:
    """
    Health of one external dependency as seen by one strategy thread
    ("broker", "market_data"). Not thread-safe by design: each strategy owns
    its trackers (shared state is the rate limiter, core/ratelimit.py).

    Log volume is bounded: the first failure of an episode is logged in full,
    repeats at most every `log_repeat` seconds (with a count), recovery once.
    """

    def __init__(self, strategy, service, clock=time.monotonic, wall=None, prolonged_after=300.0,
                 log_repeat=600.0, log=None):
        self.strategy, self.service = strategy, service
        self.clock, self.log = clock, (log or _print)
        self.wall = wall or (lambda: datetime.now(timezone.utc))
        self.prolonged_after, self.log_repeat = float(prolonged_after), float(log_repeat)
        self.failures = 0
        self.total_failures = 0
        self.suppressed = 0
        self.first_failure_at = None
        self.first_failure_wall = None
        self.last_logged_at = None
        self.last_error = None
        self.last_category = None
        self.last_success_at = None

    @property
    def failing(self):
        return self.failures > 0

    def outage_seconds(self):
        return 0.0 if self.first_failure_at is None else max(0.0, self.clock() - self.first_failure_at)

    @property
    def prolonged(self):
        return self.failing and self.outage_seconds() >= self.prolonged_after

    @property
    def state(self):
        if not self.failing:
            return "ok"
        return "prolonged" if self.prolonged else "transient"

    def failure(self, exc, category=None):
        """Records a failure. Returns True when this call produced a log line."""
        category = category or classify_exception(exc) or "unknown"
        now = self.clock()
        if self.failures == 0:
            self.first_failure_at = now
            self.first_failure_wall = self.wall()
        self.failures += 1
        self.total_failures += 1
        self.last_error = short_error(exc) if isinstance(exc, BaseException) else str(exc)
        self.last_category = category
        if self.last_logged_at is None or now - self.last_logged_at >= self.log_repeat or self.failures == 1:
            extra = f" ({self.suppressed} similar failures not logged)" if self.suppressed else ""
            if self.failures == 1:
                self.log(f"[{self.strategy}] {self.service} UNAVAILABLE ({category}): {self.last_error}")
            else:
                self.log(f"[{self.strategy}] {self.service} still unavailable after "
                         f"{_fmt_duration(self.outage_seconds())}, {self.failures} consecutive failures "
                         f"({category}): {self.last_error}{extra}")
            self.last_logged_at = now
            self.suppressed = 0
            return True
        self.suppressed += 1
        return False

    def success(self):
        """Records a success. Returns the outage duration in seconds when this ends an outage, else None."""
        now = self.clock()
        self.last_success_at = now
        if self.failures == 0:
            return None
        duration = self.outage_seconds()
        self.log(f"[{self.strategy}] {self.service} RECOVERED after {_fmt_duration(duration)} "
                 f"({self.failures} consecutive failures)")
        self.failures = 0
        self.suppressed = 0
        self.first_failure_at = None
        self.first_failure_wall = None
        self.last_logged_at = None
        return duration

    def describe(self):
        if not self.failing:
            return f"{self.service} ok"
        since = self.first_failure_wall.strftime("%Y-%m-%dT%H:%M:%SZ") if self.first_failure_wall else "?"
        kind = "outage" if self.prolonged else "transient failure"
        return (f"{self.service} {kind} ({self.last_category}) since {since}, "
                f"{_fmt_duration(self.outage_seconds())}, {self.failures} consecutive failures: {self.last_error}")


def backoff_delay(attempt, base, maximum, rng=random.random):
    """
    Bounded exponential backoff with "equal jitter": attempt 1 waits base/2
    to base, attempt 2 base to 2*base, ... never more than `maximum`. The
    jitter keeps independent strategies (and processes) from retrying in
    lock-step when a shared dependency comes back.
    """
    attempt = max(1, int(attempt))
    try:
        ceiling = min(float(maximum), float(base) * (2 ** min(attempt - 1, 30)))
    except OverflowError:
        ceiling = float(maximum)
    if not math.isfinite(ceiling) or ceiling <= 0:
        return 0.0
    return ceiling / 2.0 + (ceiling / 2.0) * max(0.0, min(1.0, rng()))


class LogThrottle:
    """Prints a keyed message at most once per `every` seconds; counts what it suppressed."""

    def __init__(self, every=600.0, clock=time.monotonic, log=None):
        self.every, self.clock, self.log = float(every), clock, (log or _print)
        self._last = {}
        self._suppressed = {}

    def __call__(self, key, message):
        now = self.clock()
        last = self._last.get(key)
        if last is not None and now - last < self.every:
            self._suppressed[key] = self._suppressed.get(key, 0) + 1
            return False
        n = self._suppressed.pop(key, 0)
        self._last[key] = now
        self.log(message + (f" ({n} repeats suppressed)" if n else ""))
        return True
