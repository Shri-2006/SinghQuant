"""
Fourth pass: remaining adversarial scenarios from the assignment's list that
the outage, fills and rate-limit suites do not already drive end to end.

  25  kill-switch confirmation interrupted by an outage
  26  failed emergency liquidation, then recovery
  13  process restart between partial fills of one order
  23  broker position changed during an outage, found after reconnection
  31  two strategies sharing one account and one API key through an outage,
      and a 429 seen by one strategy pausing the other
  35  a cycle with every optional service (Discord, FRED, SearXNG) unavailable

Everything runs against in-memory fakes or a local 127.0.0.1 server; the
conftest guard refuses any other connection.
"""
import itertools

import pytest
import requests

from core import portfolio
from core.execution import submit_and_track, reconcile_open_orders
from core.logger import get_heartbeat_full, get_trades_full
from core.ratelimit import RateLimiter
from strategies.common import run_cycle, StrategyContext
from tests.conftest import make_featured_df
from tests.fakes import FakeAlpaca
from tests.outage_sim import SimClock, Schedule, FlakyAlpaca, dns_error
from tests.test_engine import make_ctx

H = 3600.0
_mono = itertools.count(0, 30)
FAST = dict(sleep_fn=lambda s: None)
EXEC = dict(sleep_fn=lambda s: None, clock_fn=lambda: next(_mono))


def _world(db_path, symbols=("SPY", "QQQ"), qty=4.0, price=100.0):
    """stable owns `qty` of each symbol at `price`; the broker is reachable until a window says otherwise."""
    clock, schedule = SimClock(), Schedule([])
    api = FlakyAlpaca(clock, schedule, calendar=False, cash=100_000.0, prices={s: price for s in symbols})
    for sym in symbols:
        res = submit_and_track(api, "stable", sym, "buy", qty, price, "fixture", db_path=db_path, **EXEC)
        assert res.status == "filled"
    frames = {s: make_featured_df(price=price, atr=price * 0.015) for s in symbols}
    return clock, schedule, api, frames


def _ctx(api, frames, db_path, clock, schedule, name="stable", **kw):
    ctx = make_ctx(name, api, dict.fromkeys(frames), db_path=db_path, **kw)

    def fetch(ticker):                       # market data follows the schedule like the broker does
        if schedule.down("market_data", clock.t):
            raise dns_error("api.polygon.io", f"/v2/aggs/ticker/{ticker}")
        return frames.get(ticker)
    ctx.fetch_frame = fetch
    ctx.alerts = []
    ctx.alert = lambda **a: ctx.alerts.append(a)
    return ctx


def _set_price(api, frames, sym, px):
    api.set_price(sym, px)
    frames[sym] = make_featured_df(price=px, atr=px * 0.015)


def _crash_to(api, frames, *symbols, px=100.0):
    for s in symbols:
        _set_price(api, frames, s, px)


def _peak_then_drop(ctx, api, frames, symbols=("SPY", "QQQ")):
    """A rally to 125 sets the strategy's peak ($1,200), then prices fall back to the
    $100 entry: a -16.7% strategy drawdown (critical for stable, limit -15%) with
    NO position below its own 5% stop loss, so only the kill switch can act. The
    next cycle is critical reading 1."""
    _crash_to(api, frames, *symbols, px=125.0)
    out = run_cycle(ctx, api, **FAST)
    assert out["risk"].level == "safe" and out["risk"].peak == pytest.approx(1200.0)
    _crash_to(api, frames, *symbols, px=100.0)


def _sells(api, symbol=None):
    return [o for o in api.submitted if o["side"] == "sell" and (symbol is None or o["symbol"] == symbol)]


def _broker_sells(api, symbol):
    """Sell orders the broker actually ACCEPTED (a submission refused at the transport never reaches it)."""
    return [o for o in api.orders.values() if o["side"] == "sell" and o["symbol"] == symbol]


# ---------------------------------------------------------------------------
# Scenario 25: kill-switch confirmation interrupted by an outage
# ---------------------------------------------------------------------------

def test_kill_switch_confirmation_survives_a_broker_outage_and_fires_after_it(db_path):
    """Reading 1 is critical, then the broker is gone for 4 h. Nothing is sold blind
    while it is down; the first post-outage reading, corroborated by the broker,
    is the confirming reading. The pending confirmation is neither lost nor
    advanced by cycles that could not read anything."""
    clock, schedule, api, frames = _world(db_path)
    ctx = _ctx(api, frames, db_path, clock, schedule)
    _peak_then_drop(ctx, api, frames)

    first = run_cycle(ctx, api, **FAST)
    assert first["risk"].level == "critical" and first["risk"].kill_now is False
    assert portfolio.get_strategy_state("stable", db_path)["critical_streak"] == 1

    schedule.windows.append((60.0, 60.0 + 4 * H, {"broker", "market_data"}))
    for t in (120.0, H, 3 * H, 4 * H):
        clock.t = t
        out = run_cycle(ctx, api, **FAST)
        assert out.get("outage") == "broker" and out["killed"] is False
        assert get_heartbeat_full("stable", db_path)["status"] == "DEGRADED"
    state = portfolio.get_strategy_state("stable", db_path)
    assert state["critical_streak"] == 1 and state["halted"] is False     # not advanced, not lost
    assert _sells(api) == []                                              # nothing sold blind

    clock.t = 4 * H + 120.0
    after = run_cycle(ctx, api, **FAST)
    assert after["killed"] is True
    assert portfolio.get_strategy_state("stable", db_path)["halted"] is True
    assert portfolio.list_positions("stable", db_path) == {}
    assert api.positions == {}
    assert [a["alert_type"] for a in ctx.alerts].count("KILL SWITCH") == 1


def test_recovery_during_the_outage_cancels_the_pending_confirmation(db_path):
    """If prices recovered while the broker was unreachable, the first reading after
    the outage resets the streak: a later single critical reading needs a fresh
    confirmation instead of combining with a reading from before the outage."""
    clock, schedule, api, frames = _world(db_path)
    ctx = _ctx(api, frames, db_path, clock, schedule)
    _peak_then_drop(ctx, api, frames)
    assert run_cycle(ctx, api, **FAST)["risk"].kill_now is False

    schedule.windows.append((60.0, 60.0 + 4 * H, {"broker"}))
    clock.t = H
    assert run_cycle(ctx, api, **FAST).get("outage") == "broker"
    _crash_to(api, frames, "SPY", "QQQ", px=125.0)                 # recovered while unreachable

    clock.t = 4 * H + 120.0
    back = run_cycle(ctx, api, **FAST)
    assert back["risk"].level == "safe" and back["killed"] is False
    assert portfolio.get_strategy_state("stable", db_path)["critical_streak"] == 0

    _crash_to(api, frames, "SPY", "QQQ", px=100.0)
    clock.t += 60.0
    again = run_cycle(ctx, api, **FAST)
    assert again["risk"].level == "critical" and again["risk"].kill_now is False and again["killed"] is False
    assert _sells(api) == []


def test_kill_switch_confirmed_on_broker_quotes_while_market_data_is_down(db_path):
    """Market data fails between the two readings but the broker answers: the
    confirming reading uses the broker's own quotes (validated as independent
    marks), so a real crash is still acted on during a market-data outage."""
    clock, schedule, api, frames = _world(db_path)
    ctx = _ctx(api, frames, db_path, clock, schedule)
    _peak_then_drop(ctx, api, frames)
    assert run_cycle(ctx, api, **FAST)["risk"].kill_now is False

    schedule.windows.append((60.0, 60.0 + 2 * H, {"market_data"}))
    clock.t = 120.0
    out = run_cycle(ctx, api, **FAST)
    assert out["market_data_failures"] == ["SPY", "QQQ"]
    assert out["killed"] is True
    assert portfolio.list_positions("stable", db_path) == {}
    sold = {o["symbol"] for o in _sells(api)}
    assert sold == {"SPY", "QQQ"}


# ---------------------------------------------------------------------------
# Scenario 26: failed emergency liquidation, then recovery
# ---------------------------------------------------------------------------

def _drop_connection_after_first_sell(api, clock, schedule, outage=4 * H):
    """The broker accepts and fills the FIRST sell, then the network drops before the
    response arrives (ambiguous), and stays down for `outage` seconds."""
    state = {"done": False}

    def submit(symbol, qty, side, **kw):
        result = FakeAlpaca.submit_order(api, symbol, qty, side, **kw)
        if side == "sell" and not state["done"]:
            state["done"] = True
            schedule.windows.append((clock.t, clock.t + outage, {"broker"}))
            raise requests.exceptions.ConnectionError("Connection aborted: RemoteDisconnected")
        return result
    api.submit_order = submit
    return state


def test_kill_switch_liquidation_interrupted_by_an_outage_completes_after_restart(db_path):
    clock, schedule, api, frames = _world(db_path)
    ctx = _ctx(api, frames, db_path, clock, schedule)
    _peak_then_drop(ctx, api, frames)
    assert run_cycle(ctx, api, **FAST)["risk"].kill_now is False

    clock.t = 60.0
    _drop_connection_after_first_sell(api, clock, schedule)
    killed = run_cycle(ctx, api, **FAST)
    assert killed["killed"] is True
    assert portfolio.get_strategy_state("stable", db_path)["halted"] is True   # persisted BEFORE liquidating (F-10)
    # The first symbol was sold at the broker but the response was lost (ambiguous);
    # the second was never sent: its pre-sale position check failed on the dead link.
    accepted = {o["symbol"] for o in api.orders.values() if o["side"] == "sell"}
    assert len(accepted) == 1
    first = accepted.pop()
    second = ({"SPY", "QQQ"} - {first}).pop()
    assert first not in api.positions and api.positions[second]["qty"] == pytest.approx(4.0)
    # Nothing is booked from a guess: the ambiguous sale is an unresolved order and
    # the ledger still owns both positions; nothing is written off.
    assert {o["symbol"] for o in portfolio.open_orders("stable", db_path=db_path)} == {first}
    assert set(portfolio.list_positions("stable", db_path)) == {"SPY", "QQQ"}

    # The process is restarted (fresh runtime) while the broker is still down.
    for t in (120.0, H, 3 * H):
        clock.t = t
        out = run_cycle(_ctx(api, frames, db_path, clock, schedule), api, **FAST)
        assert out.get("outage") == "broker"
    assert len(_broker_sells(api, first)) == 1 and _broker_sells(api, second) == []

    # Connectivity returns: the ambiguous sale is found by its client order id and
    # booked (not sent again); the halted strategy's follow-up liquidation then
    # sells the other symbol exactly once.
    clock.t = 4 * H + 120.0
    restarted = _ctx(api, frames, db_path, clock, schedule)
    back = run_cycle(restarted, api, **FAST)
    assert back["halted"] is True
    assert len(_broker_sells(api, first)) == 1
    assert len(_broker_sells(api, second)) == 1
    assert api.positions == {}
    assert portfolio.list_positions("stable", db_path) == {}
    assert portfolio.open_orders("stable", db_path=db_path) == []
    assert portfolio.get_strategy_state("stable", db_path)["halted"] is True   # stays halted until a human resets it
    sale = [e for e in portfolio.list_ledger_events("stable", first, event_type=portfolio.EVENT_FILL, db_path=db_path)
            if e["qty_delta"] < 0]
    assert len(sale) == 1 and sale[0]["qty_delta"] == pytest.approx(-4.0)

    # Later cycles have nothing left to do and never sell again.
    clock.t += 60.0
    run_cycle(restarted, api, **FAST)
    assert len(_sells(api)) == 2


# ---------------------------------------------------------------------------
# Scenario 13: restart between partial fills
# ---------------------------------------------------------------------------

def test_restart_between_partial_fills_books_each_increment_once(db_path):
    """10 shares: 3 fill @100 before a crash, 3 more @110 while the process is down,
    the last 4 @120 after a second restart. Only the database survives each
    restart; every increment is booked once at its own price."""
    clock, schedule = SimClock(), Schedule([])
    api = FlakyAlpaca(clock, schedule, calendar=False, cash=100_000.0, prices={"SPY": 100.0},
                      fill_mode="partial", partial_fraction=0.3)
    res = submit_and_track(api, "stable", "SPY", "buy", 10.0, 100.0, "entry", db_path=db_path, **EXEC)
    assert res.status in ("partial", "partially_filled", "pending")
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(3.0)
    order_id = next(iter(api.orders))

    # crash; while down, 3 more fill at 110
    api.set_price("SPY", 110.0)
    api.fill_pending(order_id, fraction=3.0 / 7.0)
    frames = {"SPY": make_featured_df(price=110.0, atr=1.6)}
    run_cycle(_ctx(api, frames, db_path, clock, schedule), api, **FAST)     # restart 1
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(6.0)
    assert portfolio.get_position("stable", "SPY", db_path)[1] == pytest.approx((300 + 330) / 6)

    # crash again; the remaining 4 fill at 120
    api.set_price("SPY", 120.0)
    api.fill_pending(order_id, fraction=1.0)
    frames["SPY"] = make_featured_df(price=120.0, atr=1.8)
    for _ in range(3):                                                       # restart 2, then repeats
        run_cycle(_ctx(api, frames, db_path, clock, schedule), api, **FAST)
    qty, avg, _ = portfolio.get_position("stable", "SPY", db_path)
    assert qty == pytest.approx(10.0)
    assert avg == pytest.approx((300 + 330 + 480) / 10)                      # 111.0
    assert api.positions["SPY"]["qty"] == pytest.approx(qty)
    assert api.positions["SPY"]["avg"] == pytest.approx(avg)
    assert portfolio.open_orders("stable", db_path=db_path) == []
    fills = portfolio.list_ledger_events("stable", "SPY", event_type=portfolio.EVENT_FILL, db_path=db_path)
    assert sorted(round(f["qty_delta"], 9) for f in fills) == [3.0, 3.0, 4.0]


# ---------------------------------------------------------------------------
# Scenario 23: broker position discrepancy discovered after reconnection
# ---------------------------------------------------------------------------

def test_position_closed_at_the_broker_during_an_outage_is_flagged_after_reconnection(db_path):
    """While the bot could not reach the broker, QQQ disappeared from the account
    (closed by hand in the Alpaca UI, or a paper reset). After reconnection it is
    flagged for manual reconciliation (owner decision D1-B): not written off, not
    sold, alerted once; SPY is unaffected and trading resumes only once the broker
    has been reconciled."""
    clock, schedule, api, frames = _world(db_path)
    ctx = _ctx(api, frames, db_path, clock, schedule)
    assert run_cycle(ctx, api, **FAST)["risk"].level == "safe"

    schedule.windows.append((60.0, 60.0 + 6 * H, {"broker", "market_data"}))
    clock.t = H
    assert run_cycle(ctx, api, **FAST).get("outage") == "broker"
    del api.positions["QQQ"]                                      # changed while unreachable

    clock.t = 6 * H + 120.0
    for _ in range(3):
        out = run_cycle(ctx, api, **FAST)
        clock.t += 60.0
    assert out["risk"].discrepancy_symbols == ["QQQ"]
    assert portfolio.get_position_qty("stable", "QQQ", db_path) == pytest.approx(4.0)        # preserved
    assert portfolio.get_discrepancy_qty("stable", "QQQ", db_path) == pytest.approx(4.0)     # flagged
    assert portfolio.list_ledger_events("stable", "QQQ", event_type="WRITE_OFF_DRIFT", db_path=db_path) == []
    assert _sells(api) == []
    assert [a["alert_type"] for a in ctx.alerts].count("LEDGER DISCREPANCY") == 1
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Scenario 31 / 8: two strategies, one account, one key
# ---------------------------------------------------------------------------

def test_two_strategies_sharing_one_account_ride_out_an_outage_without_cross_contamination(db_path):
    clock, schedule = SimClock(), Schedule([])
    api = FlakyAlpaca(clock, schedule, calendar=False, cash=100_000.0,
                      prices={"SPY": 100.0, "NVDA": 150.0})
    for strat, sym, qty, px in (("stable", "SPY", 4.0, 100.0), ("risky1", "SPY", 0.5, 100.0),
                                ("risky1", "NVDA", 0.6, 150.0)):
        assert submit_and_track(api, strat, sym, "buy", qty, px, "x", db_path=db_path, **EXEC).status == "filled"
    assert api.positions["SPY"]["qty"] == pytest.approx(4.5)          # one account-wide position
    frames = {"SPY": make_featured_df(price=100.0, atr=1.5), "NVDA": make_featured_df(price=150.0, atr=2.2)}
    stable = _ctx(api, {"SPY": None}, db_path, clock, schedule, name="stable")
    risky1 = _ctx(api, {"SPY": None, "NVDA": None}, db_path, clock, schedule, name="risky1")
    for c in (stable, risky1):
        c.fetch_frame = (lambda ticker: (_ for _ in ()).throw(dns_error("api.polygon.io"))
                         if schedule.down("market_data", clock.t) else frames.get(ticker))

    schedule.windows.append((60.0, 60.0 + 3 * H, {"broker", "market_data"}))
    for t in (120.0, H, 2 * H):
        clock.t = t
        for c in (stable, risky1):
            assert run_cycle(c, api, **FAST).get("outage") == "broker"
    assert {get_heartbeat_full(n, db_path)["status"] for n in ("stable", "risky1")} == {"DEGRADED"}

    clock.t = 3 * H + 120.0
    outs = {c.name: run_cycle(c, api, **FAST) for c in (stable, risky1)}
    for name, out in outs.items():
        assert out.get("outage") is None
        assert out["risk"].discrepancy_symbols == [], name    # the other's share is not "missing"
        assert out["risk"].level == "safe"
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(4.0)
    assert portfolio.get_position_qty("risky1", "SPY", db_path) == pytest.approx(0.5)
    assert portfolio.get_position_qty("risky1", "NVDA", db_path) == pytest.approx(0.6)
    assert _sells(api) == []


class _FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_a_429_seen_by_one_strategy_pauses_the_other_strategy_on_the_same_key():
    """Two strategy threads, one Alpaca key, one shared limiter (as get_api builds it).
    stable is answered 429 Retry-After: 30; risky1's next request waits out the
    pause instead of reaching the server, then succeeds. Local server only."""
    from tests.test_fourth_pass_ratelimit import _Server, _alpaca
    server = _Server()
    try:
        clk = _FakeClock()
        shared = RateLimiter("alpaca", 1000, clock=clk, sleep=clk.sleep)
        stable_api, risky1_api = _alpaca(server, shared), _alpaca(server, shared)
        server.mode = {"kind": "429", "retry_after": 30}
        with pytest.raises(Exception):
            stable_api.get_clock()
        server.mode = {"kind": "ok"}
        t0 = clk.t
        assert risky1_api.get_clock().is_open is True
        assert clk.t - t0 >= 30.0                     # waited for the shared pause
        assert len(server.hits) == 2                  # one 429, one success: no hammering
        assert shared.penalties == 1
    finally:
        server.close()


# ---------------------------------------------------------------------------
# Scenario 35: a cycle with every optional service unavailable
# ---------------------------------------------------------------------------

def test_cycle_with_discord_fred_and_searxng_all_unavailable(db_path, monkeypatch, capsys):
    """The real effective_vix (FRED + SearXNG) and the real send_alert (Discord, not
    configured) are wired in; the conftest guard refuses every non-loopback
    connection and nothing listens on the SearXNG port. The cycle trades on, a kill
    switch still fires and halts, and nothing is retried in a tight loop."""
    import data.discord_notifier as dn
    import data.macro_fetcher as mf
    import models.regime_detector as rd
    from strategies.common import effective_vix
    from models.regime_detector import get_regime_for_strategy

    monkeypatch.setattr(dn, "DISCORD_WEBHOOK_URL", "")
    monkeypatch.setattr(mf, "SEARXNG_URL", "http://127.0.0.1:9/search")
    monkeypatch.setattr(mf, "_search_failed_at", None)
    monkeypatch.setattr(mf, "_macro_cache", {"signal": None, "timestamp": 0})
    monkeypatch.setattr(rd, "_vix_cache", {"value": None, "at": None, "failed_at": None})
    fred_calls = []
    real_fetch = rd._fetch_vix
    monkeypatch.setattr(rd, "_fetch_vix", lambda: fred_calls.append(1) or real_fetch())

    clock, schedule, api, frames = _world(db_path)
    ctx = _ctx(api, frames, db_path, clock, schedule, macro_context=effective_vix,
               regime_ok=get_regime_for_strategy)
    ctx.alert = dn.send_alert

    for _ in range(3):
        out = run_cycle(ctx, api, **FAST)
        assert out["risk"].level == "safe"
    _peak_then_drop(ctx, api, frames)
    run_cycle(ctx, api, **FAST)
    assert run_cycle(ctx, api, **FAST)["killed"] is True
    assert portfolio.get_strategy_state("stable", db_path)["halted"] is True
    assert len(fred_calls) == 1                          # failure cached: not retried every cycle
    printed = capsys.readouterr().out
    assert "Traceback" not in printed


# ---------------------------------------------------------------------------
# Observability: status during a market-data-only outage (found by the CLI)
# ---------------------------------------------------------------------------

def test_status_stays_degraded_through_a_market_data_outage(db_path):
    """Before: the in-cycle progress heartbeat wrote RUNNING and the end of the cycle
    wrote DEGRADED, so the dashboard flipped between the two every cycle for the
    whole outage. The status now stays DEGRADED until market data is back."""
    from tests.outage_sim import simulate
    from tests.test_fourth_pass_outage import _world as dec18_world, _ctx as dec18_ctx
    clock, schedule, api = dec18_world(db_path, [(0, 2 * H, {"market_data"})])
    ctx = dec18_ctx(api, clock, schedule, db_path)
    res = simulate(ctx, api, clock, 3 * H, db_path)
    assert res.watchdog_failures == []
    during = [s for t, s, _, _ in res.heartbeats if 600 <= t < 2 * H]
    assert during and set(during) == {"DEGRADED"}
    assert any(s == "RUNNING" for t, s, _, _ in res.heartbeats if t > 2 * H + 600)


# ---------------------------------------------------------------------------
# tools/outage_simulation.py (separate process: its isolation must not leak here)
# ---------------------------------------------------------------------------

def _run_tool(*args, timeout=300):
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return subprocess.run([sys.executable, "-m", "tools.outage_simulation", *args], cwd=root,
                          capture_output=True, text=True, timeout=timeout)


def test_outage_simulation_tool_reports_a_passing_scenario(tmp_path):
    import json
    out = tmp_path / "report.json"
    proc = _run_tool("--scenario", "broker-only", "--json", str(out))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "RESULT: PASS" in proc.stdout
    report = json.loads(out.read_text())
    assert report["passed"] is True and report["watchdog_failures"] == []
    assert report["broker_calls_failed"] > 0 and report["orders_while_broker_unreachable"] == []
    assert any(e["status"] == "DEGRADED" for e in report["status_timeline"])


def test_outage_simulation_tool_never_writes_into_an_existing_database(tmp_path):
    existing = tmp_path / "trades.db"
    existing.write_bytes(b"not to be touched")
    proc = _run_tool("--both-down", "1:2", "--keep-db", str(existing))
    assert proc.returncode == 2
    assert existing.read_bytes() == b"not to be touched"


# ---------------------------------------------------------------------------
# Outage vs internal fault: what classify_exception treats as external
# ---------------------------------------------------------------------------

def _classification_cases():
    import http.client
    import json
    import socket
    import sqlite3
    import ssl
    from urllib3.exceptions import MaxRetryError, ProtocolError, SSLError as U3SSLError
    from core.resilience import NETWORK, TIMEOUT, SERVER_ERROR, STORAGE_BUSY
    resp = requests.Response()
    resp.status_code, resp._content = 200, b"<html>Please sign in to the network</html>"
    try:
        resp.json()
    except Exception as e:          # requests.exceptions.JSONDecodeError
        portal = e
    return [
        ("dns", socket.gaierror(-3, "Temporary failure in name resolution"), NETWORK),
        ("dns via urllib3", dns_error("paper-api.alpaca.markets"), NETWORK),
        ("tls handshake", requests.exceptions.SSLError("EOF occurred in violation of protocol"), NETWORK),
        ("tls via urllib3", MaxRetryError(None, "/v2/clock", U3SSLError("bad handshake")), NETWORK),
        ("cert verify", ssl.SSLCertVerificationError("certificate verify failed"), NETWORK),
        ("connection reset", ProtocolError("Connection aborted.", ConnectionResetError(104, "reset")), NETWORK),
        ("remote closed", http.client.RemoteDisconnected("Remote end closed connection"), NETWORK),
        ("truncated body", http.client.IncompleteRead(b"partial"), NETWORK),
        ("chunked", requests.exceptions.ChunkedEncodingError("Connection broken"), NETWORK),
        ("bad gzip", requests.exceptions.ContentDecodingError("incorrect header check"), NETWORK),
        ("network unreachable", OSError(101, "Network is unreachable"), NETWORK),
        ("socket timeout", socket.timeout("timed out"), TIMEOUT),
        ("captive portal html", portal, SERVER_ERROR),
        ("db locked", sqlite3.OperationalError("database is locked"), STORAGE_BUSY),
        # internal faults: must stay visible to the watchdog
        ("value error", ValueError("could not convert string to float"), None),
        ("key error", KeyError("close"), None),
        ("type error", TypeError("unsupported operand"), None),
        ("local json", json.JSONDecodeError("Expecting value", "", 0), None),
        ("request body not json", requests.exceptions.InvalidJSONError("Out of range float values"), None),
        ("schema", sqlite3.OperationalError("no such table: positions"), None),
    ]


@pytest.mark.parametrize("name,exc,expected", _classification_cases(), ids=[c[0] for c in _classification_cases()])
def test_outage_and_fault_classification(name, exc, expected):
    from core.resilience import classify_exception
    assert classify_exception(exc) == expected
