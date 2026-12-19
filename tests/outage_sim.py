"""
Deterministic outage simulation harness (fourth pass).

Runs the REAL strategy loop (strategies.common.run_forever) and the REAL
watchdog decision (run.Supervisor.check) against fake services on a
simulated clock, so a 4-hour, 24-hour or 7-day outage scenario takes a
fraction of a second and never touches the network:

  * SimClock          simulated monotonic + wall time; every heartbeat,
                      order timestamp and watchdog age is read from it;
  * Schedule          outage windows per service ("broker", "market_data");
  * FlakyAlpaca       tests.fakes.FakeAlpaca that raises the exception a real
                      DNS failure raises (requests ConnectionError wrapping
                      urllib3 NameResolutionError) while the broker is down,
                      with a weekday 14:30-21:00 UTC market calendar;
  * flaky_fetcher     market-data fetcher raising urllib3 MaxRetryError
                      (NameResolutionError) while market data is down;
  * simulate()        drives one strategy and returns a SimResult with every
                      watchdog verdict, heartbeat sample and order.

Used by tests/test_fourth_pass_outage.py and tools/outage_simulation.py.
"""
import socket
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import requests
from urllib3.exceptions import MaxRetryError, NameResolutionError

from tests.fakes import FakeAlpaca

DEFAULT_START = datetime(2026, 12, 18, 14, 31, 34, tzinfo=timezone.utc)   # 09:31:34 EST, first cycle on Dec 18


class SimClock:
    def __init__(self, start=DEFAULT_START):
        self.t = 0.0
        self.start = start

    def monotonic(self):
        return self.t

    def wall(self):
        return self.start + timedelta(seconds=self.t)

    def iso(self):
        return self.wall().replace(tzinfo=None).isoformat()

    def advance(self, seconds):
        self.t += max(0.0, float(seconds))


@dataclass
class Schedule:
    """Outage windows: [(start_s, end_s, {"broker", "market_data"}), ...] in simulated seconds."""
    windows: list = field(default_factory=list)

    def down(self, service, t):
        return any(a <= t < b and service in svcs for a, b, svcs in self.windows)


def dns_error(host, path="/v2/clock"):
    nre = NameResolutionError(host, None, socket.gaierror(-3, "Temporary failure in name resolution"))
    return MaxRetryError(None, path, nre)


def market_open_at(wall):
    """Weekday 14:30-21:00 UTC (holidays ignored)."""
    if wall.weekday() >= 5:
        return False
    minutes = wall.hour * 60 + wall.minute
    return 14 * 60 + 30 <= minutes < 21 * 60


def next_open_after(wall):
    t = wall.replace(second=0, microsecond=0)
    for _ in range(8 * 24 * 60):
        t += timedelta(minutes=1)
        if market_open_at(t):
            return t
    return wall + timedelta(days=1)


BROKER_METHODS = ("get_account", "get_clock", "get_position", "list_positions", "submit_order", "get_order",
                  "get_order_by_client_order_id", "list_orders", "close_position")


class FlakyAlpaca(FakeAlpaca):
    def __init__(self, clock, schedule, calendar=True, **kw):
        super().__init__(**kw)
        self.sim_clock, self.schedule, self.calendar = clock, schedule, calendar
        self.failed_calls = 0
        self.calls = 0

    def _guard(self, name):
        self.calls += 1
        if self.schedule.down("broker", self.sim_clock.t):
            self.failed_calls += 1
            raise requests.exceptions.ConnectionError(dns_error("paper-api.alpaca.markets", f"/v2/{name}"))

    def __getattribute__(self, name):
        if name in BROKER_METHODS:
            object.__getattribute__(self, "_guard")(name)
        return object.__getattribute__(self, name)

    def get_clock(self):
        now = self.sim_clock.wall()
        if not self.calendar:
            return SimpleNamespace(is_open=True, timestamp=now, next_open=now, next_close=now + timedelta(hours=6))
        is_open = market_open_at(now)
        return SimpleNamespace(is_open=is_open, timestamp=now, next_open=now if is_open else next_open_after(now),
                               next_close=now + timedelta(hours=6))


def flaky_fetcher(clock, schedule, prices, frame_factory):
    """ticker -> featured frame anchored at the simulated date, or a DNS failure while market data is down."""
    state = {"calls": 0, "failed": 0}

    def fetch(ticker):
        state["calls"] += 1
        if schedule.down("market_data", clock.t):
            state["failed"] += 1
            raise dns_error("api.polygon.io", f"/v2/aggs/ticker/{ticker}")
        return frame_factory(price=prices[ticker], atr=prices[ticker] * 0.015, now=clock.wall())
    fetch.state = state
    return fetch


class _Alive:
    """Stands in for a live strategy thread: the simulated loop runs in the caller's thread."""
    def is_alive(self):
        return True


@contextmanager
def simulated_time(clock):
    """Routes every wall/monotonic time source the engine and watchdog read through `clock`."""
    import run
    from core import logger, portfolio, lifecycle, execution
    import strategies.common as common

    class _SimDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            w = clock.wall()
            return w.astimezone(tz) if tz is not None else w.replace(tzinfo=None)

    saved = [(logger, "utc_now_iso", logger.utc_now_iso), (portfolio, "utc_now_iso", portfolio.utc_now_iso),
             (lifecycle, "utc_now_iso", lifecycle.utc_now_iso), (common, "utcnow", common.utcnow),
             (run, "datetime", run.datetime), (execution, "datetime", execution.datetime),
             (lifecycle, "datetime", lifecycle.datetime)]
    logger.utc_now_iso = clock.iso
    portfolio.utc_now_iso = clock.iso
    lifecycle.utc_now_iso = clock.iso
    common.utcnow = clock.wall
    run.datetime = _SimDatetime
    execution.datetime = _SimDatetime
    lifecycle.datetime = _SimDatetime
    try:
        yield
    finally:
        for mod, name, value in saved:
            setattr(mod, name, value)


@dataclass
class SimResult:
    verdicts: list = field(default_factory=list)      # (t, dead, hung) for every failing watchdog pass
    heartbeats: list = field(default_factory=list)    # (t, status, ready, degraded_reason) samples
    max_heartbeat_age: float = 0.0
    cycles: int = 0
    log: list = field(default_factory=list)
    stopped_at: float = None

    @property
    def watchdog_failures(self):
        return [v for v in self.verdicts if v[1] or v[2]]

    def first_failure_at(self):
        f = self.watchdog_failures
        return f[0][0] if f else None


def simulate(ctx, api, clock, duration, db_path, hang_seconds=1800, interval=30, stop_on_failure=True,
             capture_log=True, on_tick=None, hooks=None):
    """
    Runs run_forever(ctx) on the simulated clock for `duration` seconds,
    calling Supervisor.check() every `interval` simulated seconds exactly as
    run.Supervisor.watch() does. Returns a SimResult.
    """
    import builtins
    import run
    from core.logger import get_heartbeat_full
    from strategies.common import run_forever

    import random
    ctx.runtime.setdefault("rng", random.Random(1234).random)   # deterministic backoff jitter
    res = SimResult()
    stop = threading.Event()
    sup = run.Supervisor({}, db_path=db_path, alert=lambda **kw: None, stop_event=stop, interval=interval,
                         hang_seconds=hang_seconds, clock=clock.monotonic)
    sup.threads = {ctx.name: _Alive()}
    sup._started_at = clock.monotonic()
    next_check = [clock.t + interval]

    def tick_to(target):
        while next_check[0] <= target and not stop.is_set():
            clock.t = next_check[0]
            dead, hung = sup.check()
            hb = get_heartbeat_full(ctx.name, db_path)
            if hb:
                age = (clock.wall().replace(tzinfo=None) - datetime.fromisoformat(hb["last_seen"])).total_seconds()
                res.max_heartbeat_age = max(res.max_heartbeat_age, age)
                res.heartbeats.append((clock.t, hb["status"], hb["ready"], hb["degraded_reason"]))
            if dead or hung:
                res.verdicts.append((clock.t, dead, hung))
                if stop_on_failure:
                    stop.set()
                    res.stopped_at = clock.t
            if on_tick:
                on_tick(clock.t)
            next_check[0] += interval
            if clock.t >= duration:
                stop.set()
        clock.t = max(clock.t, target)

    def sleep_fn(secs):
        tick_to(clock.t + max(0.0, float(secs)))
        if clock.t >= duration:
            stop.set()

    if hooks is not None:
        hooks["sleep"], hooks["stop"], hooks["result"] = sleep_fn, stop, res
    printed = res.log
    real_print = builtins.print

    def capture(*a, **kw):
        printed.append(" ".join(str(x) for x in a))

    if capture_log:
        builtins.print = capture
    try:
        with simulated_time(clock):
            run_forever(ctx, api=api, sleep_fn=sleep_fn, stop_event=stop)
    finally:
        builtins.print = real_print
    return res
