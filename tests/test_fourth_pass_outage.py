"""
Fourth pass, P0: network-outage resilience (December 18, 2026 incident).

Reconstruction of the incident from the code (see FOURTH_PASS_VALIDATION.md):
a household DNS outage made every broker call raise. `api.get_clock()` at
the top of run_cycle was unguarded, the exception escaped to run_forever's
generic handler, which slept 60 s WITHOUT writing a heartbeat; 1800 s later
the watchdog declared the responsive thread HUNG and exited the process
(exit 3). Every restart hit the same wall 30 minutes later (17:42, 18:12,
18:43 UTC) until Docker's `on-failure:2` allowance was spent, and the
process was gone when connectivity returned at 16:20 EST.

These tests drive the REAL run_forever and the REAL Supervisor.check() on a
simulated clock (tests/outage_sim.py) against fake services that raise the
exceptions a real DNS failure raises.
"""
import threading
from datetime import timedelta

import pytest

import run
from core import lifecycle, portfolio
from core.config import WATCHDOG_HANG_SECONDS, PAUSED_HEARTBEAT_SECONDS
from core.execution import submit_and_track
from core.logger import get_heartbeat_full, db_connection
from strategies.common import Decision
from tests.conftest import make_featured_df
from tests.outage_sim import SimClock, Schedule, FlakyAlpaca, flaky_fetcher, simulate, next_open_after
from tests.test_engine import make_ctx

H = 3600.0
# Dec 18, simulated from the first completed cycle (09:31:34 EST = t 0).
DNS_DOWN_AT = 2 * H + 39 * 60 + 43          # 12:11:17 EST, first recorded DNS failure
DNS_BACK_AT = 6 * H + 48 * 60 + 26          # ~16:20 EST, connectivity reportedly returned

DEC18_STABLE = {"SPY": (0.2781, 715.844), "QQQ": (0.2997, 664.592), "AAPL": (0.6084, 329.118),
                "MSFT": (0.4554, 442.186), "DIA": (0.4080, 490.272)}
DEC18_RISKY1 = {"NVDA": (0.3629, 135.742)}


def seed_dec18(api, db_path):
    """Books the six December 18 fills through the real execution path (FakeAlpaca fills at those prices)."""
    for strategy, fills in (("stable", DEC18_STABLE), ("risky1", DEC18_RISKY1)):
        for sym, (qty, px) in fills.items():
            api.set_price(sym, px)
            res = submit_and_track(api, strategy, sym, "buy", qty, px, "dec18 fixture", db_path=db_path,
                                   sleep_fn=lambda s: None, clock_fn=lambda: 0.0)
            assert res.status == "filled", res


def _ctx(api, clock, schedule, db_path, name="stable", decide=None, symbols=None, cycle_sleep=60.0, **kw):
    symbols = symbols or (list(DEC18_STABLE) if name == "stable" else list(DEC18_RISKY1))
    prices = {s: api.prices[s] for s in symbols}
    ctx = make_ctx(name, api, {s: None for s in symbols}, decide=decide, db_path=db_path,
                   per_ticker_sleep=20.0, cycle_sleep=cycle_sleep, **kw)
    ctx.fetch_frame = flaky_fetcher(clock, schedule, prices, make_featured_df)
    return ctx


def _world(db_path, windows, start=None, cash=100_000.0, calendar=True):
    clock = SimClock(start) if start else SimClock()
    schedule = Schedule(windows)
    api = FlakyAlpaca(clock, schedule, calendar=calendar, cash=cash)
    seed_dec18(api, db_path)
    return clock, schedule, api


def _status_during(res, a, b):
    return {s for t, s, _, _ in res.heartbeats if a <= t < b}


# ---------------------------------------------------------------------------
# Scenario 1 / 7 / 15: the December 18 four-hour DNS outage, both services down
# ---------------------------------------------------------------------------

def test_dec18_four_hour_dns_outage_never_trips_the_watchdog_and_recovers(db_path):
    clock, schedule, api = _world(db_path, [(DNS_DOWN_AT, DNS_BACK_AT, {"broker", "market_data"})])
    ctx = _ctx(api, clock, schedule, db_path)
    # Dec 18 2026 is a Friday and connectivity returned after the 16:00 EST close,
    # so run on through the weekend to one hour after Monday's open.
    monday_open = next_open_after(clock.start + timedelta(seconds=DNS_BACK_AT))
    end = (monday_open - clock.start).total_seconds() + H
    res = simulate(ctx, api, clock, end, db_path)

    assert res.watchdog_failures == [], f"watchdog would have exited the process: {res.verdicts[:3]}"
    # Liveness stayed fresh by a wide margin throughout the outage.
    assert res.max_heartbeat_age < WATCHDOG_HANG_SECONDS / 3
    # The outage is VISIBLE: degraded, not ready, with the broker named in the reason.
    during = [(s, r, d) for t, s, r, d in res.heartbeats if DNS_DOWN_AT + 600 <= t < DNS_BACK_AT]
    assert during and all(s == "DEGRADED" and r is False for s, r, _ in during)
    assert all("broker" in d and "network" in d for _, _, d in during)
    # It recovered by itself: right after the outage it reports the market closed
    # (not the broker), and at Monday's open it is RUNNING and ready again.
    after_close = [(s, d) for t, s, r, d in res.heartbeats if DNS_BACK_AT + 600 < t < end - 2 * H]
    assert after_close and all(s == "PAUSED" and "broker" not in (d or "") for s, d in after_close)
    final = [(s, r) for t, s, r, _ in res.heartbeats if t > end - H / 2]
    assert final and final[-1] == ("RUNNING", True)
    # Inventory untouched: no write-off, no flag, no order during the outage.
    for sym, (qty, _) in DEC18_STABLE.items():
        assert portfolio.get_position_qty("stable", sym, db_path) == pytest.approx(qty)
    assert portfolio.get_discrepancies("stable", db_path) == {}
    assert len(api.submitted) == len(DEC18_STABLE) + len(DEC18_RISKY1)


def test_outage_retries_are_bounded_backed_off_and_logging_stays_small(db_path):
    """Scenario 30: a four-hour outage must not produce a tight loop or thousands of log lines."""
    clock, schedule, api = _world(db_path, [(600, 600 + 4 * H, {"broker", "market_data"})])
    ctx = _ctx(api, clock, schedule, db_path)
    res = simulate(ctx, api, clock, 600 + 4 * H, db_path)
    assert res.watchdog_failures == []
    # Broker probes during the outage: backoff caps the cadence (no tight retry loop) ...
    assert api.failed_calls <= 4 * H / 60
    # ... and log lines stay bounded (first failure in full, then summaries every 10 min).
    outage_lines = [line for line in res.log if "UNAVAILABLE" in line or "still unavailable" in line]
    assert 1 <= len(outage_lines) <= 4 * 6 + 4
    assert len(res.log) < 400


# ---------------------------------------------------------------------------
# Scenario 2 / 3 / 4: 24-hour outage, a simulated week, flapping connectivity
# ---------------------------------------------------------------------------

def test_twenty_four_hour_outage_then_recovery(db_path):
    clock, schedule, api = _world(db_path, [(H, 25 * H, {"broker", "market_data"})])
    ctx = _ctx(api, clock, schedule, db_path)
    res = simulate(ctx, api, clock, 30 * H, db_path)
    assert res.watchdog_failures == []
    assert res.max_heartbeat_age < WATCHDOG_HANG_SECONDS / 3
    assert _status_during(res, 2 * H, 25 * H) == {"DEGRADED"}
    assert any(s in ("RUNNING", "PAUSED") for t, s, _, _ in res.heartbeats if t > 26 * H)
    assert any("RECOVERED" in line for line in res.log)


def test_seven_day_operation_with_several_independent_interruptions(db_path):
    """
    Scenario 3: a simulated week on the equity calendar (Friday Dec 18 14:31 UTC
    to the next Friday), with interruptions placed in trading hours:
    Friday DNS outage, Monday Polygon-only, Tuesday Alpaca-only, a 28-hour
    outage spanning Wednesday's session and Thursday's open, and a short one Thursday.
    A 5-minute cycle keeps the run fast; the logic is cadence-independent.
    """
    windows = [(2 * H, 4 * H, {"broker", "market_data"}),
               (73 * H, 74 * H, {"market_data"}),
               (97 * H, 99 * H, {"broker"}),
               (118 * H, 146 * H, {"broker", "market_data"}),
               (148 * H, 148.5 * H, {"broker", "market_data"})]
    clock, schedule, api = _world(db_path, windows)
    ctx = _ctx(api, clock, schedule, db_path, cycle_sleep=300.0)
    res = simulate(ctx, api, clock, 7 * 24 * H, db_path)
    assert res.watchdog_failures == []
    assert res.max_heartbeat_age < WATCHDOG_HANG_SECONDS / 3
    recovered = [line for line in res.log if "RECOVERED" in line]
    assert sum("broker RECOVERED" in line for line in recovered) >= 4
    assert sum("market_data RECOVERED" in line for line in recovered) >= 1
    for sym, (qty, _) in DEC18_STABLE.items():
        assert portfolio.get_position_qty("stable", sym, db_path) == pytest.approx(qty)
    assert portfolio.get_discrepancies("stable", db_path) == {}
    # outage noise stays bounded: first failure + one summary per 10 minutes per outage
    outage_lines = [line for line in res.log if "UNAVAILABLE" in line or "still unavailable" in line]
    outage_hours = 2 + 1 + 2 + 28 + 0.5
    assert len(outage_lines) <= outage_hours * 6 + 2 * len(windows)


def test_intermittent_connectivity_flapping(db_path):
    """Scenario 4: 2 minutes up, 5 minutes down, for six hours."""
    windows = [(t, t + 300, {"broker", "market_data"}) for t in range(600, int(6 * H), 420)]
    clock, schedule, api = _world(db_path, windows)
    ctx = _ctx(api, clock, schedule, db_path, decide=lambda *a: Decision("BUY", 1))
    res = simulate(ctx, api, clock, 6 * H, db_path)
    assert res.watchdog_failures == []
    assert res.max_heartbeat_age < WATCHDOG_HANG_SECONDS / 3
    assert portfolio.get_discrepancies("stable", db_path) == {}
    # every order the engine placed is accounted for: nothing stuck "submitting"
    assert all(o["status"] != "submitting" for o in portfolio.open_orders("stable", db_path=db_path))


# ---------------------------------------------------------------------------
# Scenario 5 / 6: one dependency down, the other available
# ---------------------------------------------------------------------------

def test_broker_down_market_data_up(db_path):
    clock, schedule, api = _world(db_path, [(600, 600 + 2 * H, {"broker"})])
    ctx = _ctx(api, clock, schedule, db_path, decide=lambda *a: Decision("BUY", 1))
    res = simulate(ctx, api, clock, 600 + 3 * H, db_path)
    assert res.watchdog_failures == []
    during = [d for t, s, r, d in res.heartbeats if 1200 <= t < 600 + 2 * H]
    assert during and all("broker" in d for d in during)
    # the broker really was unreachable, and no order was recorded or sent meanwhile
    assert api.failed_calls > 0
    a = (clock.start + timedelta(seconds=600)).replace(tzinfo=None).isoformat()
    b = (clock.start + timedelta(seconds=600 + 2 * H)).replace(tzinfo=None).isoformat()
    with db_connection(db_path) as conn:
        stamps = [r[0] for r in conn.execute("SELECT submitted_at FROM orders WHERE strategy = 'stable'")]
    assert stamps and not any(a <= t < b for t in stamps)


def test_market_data_down_broker_up_keeps_protective_exits(db_path):
    """Scenario 6: Polygon down. The stop loss still runs on the broker's own quote."""
    clock, schedule, api = _world(db_path, [(0, 3 * H, {"market_data"})])
    api.set_price("AAPL", 329.118 * 0.90)                       # AAPL -10%: beyond stable's 5% stop
    ctx = _ctx(api, clock, schedule, db_path)
    res = simulate(ctx, api, clock, 1800, db_path)
    assert res.watchdog_failures == []
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == 0.0   # protective exit executed
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(0.2781)  # nothing else sold
    sells = [o for o in api.submitted if o["side"] == "sell"]
    assert [o["symbol"] for o in sells] == ["AAPL"]
    last = res.heartbeats[-1]                     # as the supervisor last saw it, before the test stopped it
    assert last[1] == "DEGRADED" and last[2] is False and "market_data" in last[3]


# ---------------------------------------------------------------------------
# Scenario 21: market closes and reopens during an outage
# ---------------------------------------------------------------------------

def test_market_close_and_reopen_during_an_outage(db_path):
    # Thursday 12:11 EST until Friday 11:11 EST: spans the close, the night and the reopen.
    down, up = DNS_DOWN_AT, DNS_DOWN_AT + 23 * H
    thursday = SimClock().start - timedelta(days=1)
    clock, schedule, api = _world(db_path, [(down, up, {"broker", "market_data"})], start=thursday)
    ctx = _ctx(api, clock, schedule, db_path)
    res = simulate(ctx, api, clock, up + 3 * H, db_path)
    assert res.watchdog_failures == []
    assert _status_during(res, down + 600, up) == {"DEGRADED"}
    after = [(t, s, r) for t, s, r, _ in res.heartbeats if t > up + 1800]
    assert after and after[-1][1:] == ("RUNNING", True)


# ---------------------------------------------------------------------------
# Scenario 17 / 18: genuine failures stay detectable
# ---------------------------------------------------------------------------

def test_persistent_internal_fault_is_still_detected_by_the_watchdog(db_path):
    """A programming error every cycle is NOT an outage: no liveness heartbeat, the watchdog fires."""
    clock, schedule, api = _world(db_path, [])
    ctx = _ctx(api, clock, schedule, db_path)

    def broken():
        raise TypeError("unsupported operand type(s) for -: 'NoneType' and 'float'")
    ctx.macro_context = broken                   # raises inside run_cycle, outside any per-ticker guard
    res = simulate(ctx, api, clock, 3 * H, db_path)
    failures = res.watchdog_failures
    assert failures and failures[0][2] == ["stable"]          # reported HUNG
    assert failures[0][0] <= WATCHDOG_HANG_SECONDS + 15 * 60
    at_failure = [h for h in res.heartbeats if h[0] <= failures[0][0]][-1]
    assert at_failure[1] == "FAULT" and at_failure[2] is False and "TypeError" in at_failure[3]


def test_genuinely_hung_thread_is_detected(db_path):
    """Scenario 17: a thread blocked forever (e.g. a socket read with no timeout) writes nothing: reported hung."""
    clock, schedule, api = _world(db_path, [])
    ctx = _ctx(api, clock, schedule, db_path)
    hooks, calls = {}, {"n": 0}

    def fetch(ticker):
        calls["n"] += 1
        if calls["n"] > 2 * len(DEC18_STABLE):          # third cycle: blocked inside a network read
            while not hooks["stop"].is_set():
                hooks["sleep"](60)                       # simulated time passes; the watchdog keeps checking
            return None
        return make_featured_df(price=api.prices[ticker], atr=1.0, now=clock.wall())
    ctx.fetch_frame = fetch
    res = simulate(ctx, api, clock, 6 * H, db_path, hooks=hooks)
    failures = res.watchdog_failures
    assert failures and failures[0][2] == ["stable"]
    blocked_at = min(t for t, s, _, _ in res.heartbeats if s == "RUNNING" and t > 0) if res.heartbeats else 0
    assert failures[0][0] <= blocked_at + WATCHDOG_HANG_SECONDS + 15 * 60


def test_dead_strategy_thread_is_still_a_failure(db_path):
    sup = run.Supervisor({"stable": lambda stop: None}, db_path=db_path, alert=lambda **kw: None, interval=0.01)
    sup.begin()
    sup.watch()
    assert sup.exit_code == run.EXIT_WATCHDOG
    sup.shutdown("watchdog_exit")


# ---------------------------------------------------------------------------
# Scenario 19 / 20: graceful shutdown during retry backoff and market-closed waits
# ---------------------------------------------------------------------------

def _real_thread(ctx, api, stop):
    from strategies.common import run_forever
    t = threading.Thread(target=run_forever, args=(ctx,), kwargs=dict(api=api, stop_event=stop), daemon=True)
    t.start()
    return t


def test_sigterm_during_outage_backoff_stops_promptly(db_path):
    import time
    from tests.fakes import FakeAlpaca, FakeAPIError

    class Down(FakeAlpaca):
        def get_clock(self):
            raise FakeAPIError("Temporary failure in name resolution", None)
    api = Down(cash=1000, prices={"SPY": 100.0})
    ctx = make_ctx("stable", api, {"SPY": make_featured_df(price=100.0)}, db_path=db_path, cycle_sleep=60)
    stop = threading.Event()
    t = _real_thread(ctx, api, stop)
    deadline = time.time() + 10
    while time.time() < deadline and (get_heartbeat_full("stable", db_path) or {}).get("status") != "DEGRADED":
        time.sleep(0.02)
    assert get_heartbeat_full("stable", db_path)["status"] == "DEGRADED"
    t0 = time.monotonic()
    stop.set()
    t.join(5)
    assert not t.is_alive() and time.monotonic() - t0 < 2
    assert get_heartbeat_full("stable", db_path)["status"] == "STOPPED"


def test_sigterm_during_market_closed_wait_stops_promptly(db_path):
    import time
    from tests.fakes import FakeAlpaca
    api = FakeAlpaca(cash=1000, prices={"SPY": 100.0}, market_open=False)
    ctx = make_ctx("stable", api, {"SPY": make_featured_df(price=100.0)}, db_path=db_path)
    stop = threading.Event()
    t = _real_thread(ctx, api, stop)
    deadline = time.time() + 10
    while time.time() < deadline and (get_heartbeat_full("stable", db_path) or {}).get("status") != "PAUSED":
        time.sleep(0.02)
    t0 = time.monotonic()
    stop.set()
    t.join(5)
    assert not t.is_alive() and time.monotonic() - t0 < 2


# ---------------------------------------------------------------------------
# Scenario 22: crash-loop protection actually reachable with the configured values
# ---------------------------------------------------------------------------

def test_crash_loop_window_can_hold_enough_watchdog_failures():
    """
    F-03: the window was 3600 s counted by STARTED_AT while a hang takes
    WATCHDOG_HANG_SECONDS (1800 s) to detect: at most one or two hang exits
    could ever be inside the window, so neither SAFE MODE (3) nor the restart
    budget (5) could ever be reached by repeated hangs.
    """
    from core import config
    per_failure = config.WATCHDOG_HANG_SECONDS + config.WATCHDOG_INTERVAL_SECONDS + 60
    assert config.CRASH_LOOP_WINDOW_SECONDS >= config.MAX_WATCHDOG_RESTARTS * per_failure
    assert config.SAFE_MODE_AFTER_UNCLEAN_EXITS <= config.MAX_WATCHDOG_RESTARTS


def test_repeated_thirty_minute_watchdog_exits_reach_safe_mode_and_the_restart_budget(db_path):
    """The Dec 18 restart pattern (exit every ~30 min) replayed against the crash-loop accounting."""
    from datetime import datetime, timezone
    from tests.outage_sim import simulated_time
    clock = SimClock(datetime(2026, 12, 18, 17, 42, 36, tzinfo=timezone.utc))
    sent = []
    exits = 0
    with simulated_time(clock):
        for i in range(7):
            sup = run.Supervisor({}, db_path=db_path, alert=lambda **kw: sent.append(kw["alert_type"]))
            sup.begin()
            clock.advance(WATCHDOG_HANG_SECONDS + 3)
            if lifecycle.unclean_exits(db_path) < sup.max_restarts:
                exits += 1
                sup.shutdown("watchdog_exit")
                clock.advance(4)
            else:
                sup.shutdown("clean")
                break
    assert "CRASH LOOP: SAFE MODE" in sent
    assert lifecycle.get_safe_mode(db_path) is not None
    assert exits == run.MAX_WATCHDOG_RESTARTS                  # bounded: the budget is reachable


def test_a_long_run_that_ends_uncleanly_is_counted(db_path):
    """Run 2 on Dec 18 started at 06:02 and ended (watchdog) at 17:42: it must count toward the window."""
    from datetime import datetime, timezone
    from tests.outage_sim import simulated_time
    clock = SimClock(datetime(2026, 12, 18, 6, 2, 16, tzinfo=timezone.utc))
    with simulated_time(clock):
        rid, _ = lifecycle.record_start(db_path)
        clock.advance(11 * H + 40 * 60)
        lifecycle.record_end(rid, "watchdog_exit", db_path)
        clock.advance(4)
        _, unclean = lifecycle.record_start(db_path)
    assert unclean == 1


# ---------------------------------------------------------------------------
# Scenario 16: the process (re)starts while the network is already down
# ---------------------------------------------------------------------------

def test_start_during_an_outage_stays_alive_and_reconciles_when_back(db_path):
    clock, schedule, api = _world(db_path, [(1, 2 * H, {"broker", "market_data"})])
    clock.t = 2                                                # the fixture was seeded just before the outage
    with db_connection(db_path) as conn:                       # an order left open by the previous run
        conn.execute("UPDATE orders SET status = 'unresolved' WHERE symbol = 'SPY' AND strategy = 'stable'")
    ctx = _ctx(api, clock, schedule, db_path, decide=lambda *a: Decision("BUY", 1))
    res = simulate(ctx, api, clock, 3 * H, db_path)
    assert res.watchdog_failures == []
    assert _status_during(res, 600, 2 * H) == {"DEGRADED"}
    assert all(r is False for t, s, r, d in res.heartbeats if t < 2 * H)        # never ready while down
    assert not any(o["status"] in ("unresolved", "submitting")
                   for o in portfolio.open_orders("stable", db_path=db_path))   # reconciled once back
    assert any("reconciliation complete" in line for line in res.log)


# ---------------------------------------------------------------------------
# Scenario 19: the database is locked (e.g. by a backup) longer than the busy timeout
# ---------------------------------------------------------------------------

def test_database_locked_by_a_backup_degrades_and_recovers(db_path, monkeypatch):
    import sqlite3
    from strategies import common
    clock, schedule, api = _world(db_path, [])
    ctx = _ctx(api, clock, schedule, db_path)
    real = common.portfolio.ensure_strategy_state
    locked_until = [0.0]

    def maybe_locked(strategy, db_path=None):
        if 1800 <= clock.t < 1800 + locked_until[0]:
            raise sqlite3.OperationalError("database is locked")
        return real(strategy, db_path)
    locked_until[0] = 600                                      # ten minutes of "database is locked"
    monkeypatch.setattr(common.portfolio, "ensure_strategy_state", maybe_locked)
    res = simulate(ctx, api, clock, 2 * H, db_path)
    assert res.watchdog_failures == []
    reasons = {d for t, s, r, d in res.heartbeats if 1800 <= t < 2400 and s == "DEGRADED"}
    assert reasons and all("storage" in d for d in reasons)
    assert not any("INTERNAL FAULT" in line for line in res.log)
    assert res.heartbeats[-1][1] == "RUNNING"
    # the storage outage is closed once cycles complete again (not reported for ever)
    assert any("storage RECOVERED" in line for line in res.log)
    assert not ctx.runtime["health"]["storage"].failing
    assert _status_during(res, 2400 + 600, 2 * H) == {"RUNNING"}
