"""
Regression tests for the independent review of 0ea5f1b (findings R1-R7).

tests/test_independent_reliability.py holds the reviewer's probes, unchanged.
This file adds the coverage the review asked for around each fix: recovery
with fresh broker evidence, restarts, concurrent writers, partial sells,
rate-limit recovery and SIGTERM. Everything runs offline against fakes, on
temporary databases, with dummy keys.
"""
import itertools

import pytest

from core import execution as ex, portfolio
from tests.conftest import make_featured_df
from tests.fakes import FakeAlpaca
from tests.test_engine import make_ctx, always, FAST
from strategies.common import run_cycle


def _symbols(api, side=None):
    return [o["symbol"] for o in api.submitted if side is None or o["side"] == side]


# ---------------------------------------------------------------------------
# R1: an order whose outcome is unknown stops every later entry at once
# ---------------------------------------------------------------------------

def _lose_spy_ack(api, monkeypatch, lookup_works):
    """SPY's buy reaches the broker (and fills) but the reply is lost; QQQ's is normal."""
    submit = api.submit_order

    def lose_first_ack(**kwargs):
        order = submit(**kwargs)
        if kwargs["symbol"] == "SPY":
            raise TimeoutError("response lost after acceptance")
        return order

    by_client_id = api.get_order_by_client_order_id

    def lookup(client_order_id):
        if not lookup_works["value"]:
            raise TimeoutError("lookup offline")
        return by_client_id(client_order_id)

    monkeypatch.setattr(api, "submit_order", lose_first_ack)
    monkeypatch.setattr(api, "get_order_by_client_order_id", lookup)


def test_lost_ack_blocks_later_entries_then_recovers_without_a_duplicate(db_path, monkeypatch):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    lookup_works = {"value": False}
    _lose_spy_ack(api, monkeypatch, lookup_works)
    frames = {s: make_featured_df(price=100, atr=1) for s in api.prices}
    ctx = make_ctx("stable", api, frames, decide=always("BUY"), db_path=db_path)

    first = run_cycle(ctx, api, **FAST)
    assert _symbols(api) == ["SPY"] and first["ready"] is False
    assert first["tickers"]["QQQ"] == "entry-blocked"
    assert any("order outcome unknown" in g for g in first["entry_gates"])

    second = run_cycle(ctx, api, **FAST)            # still no answer for SPY: still blocked
    assert _symbols(api) == ["SPY"] and second["ready"] is False

    lookup_works["value"] = True                    # fresh broker evidence arrives
    third = run_cycle(ctx, api, **FAST)
    assert _symbols(api).count("SPY") == 1          # the lost order was found, booked, never re-sent
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(api.positions["SPY"]["qty"])
    assert "QQQ" in _symbols(api)                   # entries resumed after reconciliation
    assert third["ready"] is True
    assert not portfolio.open_orders("stable", db_path=db_path)


def test_unknown_outcome_survives_a_restart(db_path, monkeypatch):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    _lose_spy_ack(api, monkeypatch, {"value": False})
    frames = {s: make_featured_df(price=100, atr=1) for s in api.prices}
    run_cycle(make_ctx("stable", api, frames, decide=always("BUY"), db_path=db_path), api, **FAST)

    # A new process: fresh runtime state, same database, the lookup still fails.
    restarted = make_ctx("stable", api, frames, decide=always("BUY"), db_path=db_path)
    result = run_cycle(restarted, api, **FAST)
    assert _symbols(api) == ["SPY"] and result["ready"] is False
    assert [o["status"] for o in ex.unverified_orders("stable", db_path)] == ["unresolved"]


def test_unknown_entry_outcome_never_blocks_a_protective_exit(db_path, monkeypatch):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    ex.submit_and_track(api, "stable", "QQQ", "buy", 1, 100, "seed", db_path=db_path, **FAST)
    _lose_spy_ack(api, monkeypatch, {"value": False})
    ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100, "entry", db_path=db_path, **FAST)
    assert [o["symbol"] for o in ex.unverified_orders("stable", db_path)] == ["SPY"]

    api.set_price("QQQ", 90)                        # QQQ's stop loss is hit
    frames = {"SPY": make_featured_df(price=100), "QQQ": make_featured_df(price=90)}
    result = run_cycle(make_ctx("stable", api, frames, decide=always("BUY"), db_path=db_path), api, **FAST)
    assert result["tickers"]["QQQ"] == "emergency-exit"
    assert portfolio.get_position_qty("stable", "QQQ", db_path) == 0
    assert _symbols(api, "buy") == ["QQQ", "SPY"]   # and still no new entry


def test_submit_refuses_any_buy_while_an_outcome_is_unknown_but_sells_proceed(db_path, monkeypatch):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    ex.submit_and_track(api, "stable", "QQQ", "buy", 1, 100, "seed", db_path=db_path, **FAST)
    _lose_spy_ack(api, monkeypatch, {"value": False})
    assert ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100, "x", db_path=db_path, **FAST).status == "unresolved"

    refused = ex.submit_and_track(api, "stable", "QQQ", "buy", 1, 100, "top-up", db_path=db_path, **FAST)
    assert refused.status == "refused" and "unknown broker outcome" in refused.message
    sold = ex.submit_and_track(api, "stable", "QQQ", "sell", 1, 100, "exit", db_path=db_path, **FAST)
    assert sold.status == "filled"


def test_fill_without_price_in_the_immediate_path_blocks_the_next_ticker(db_path, monkeypatch):
    """The later-reconciliation statuses gate entries too, not only a lost acknowledgement."""
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    submit = api.submit_order

    def no_price_for_spy(**kwargs):
        order = submit(**kwargs)
        if kwargs["symbol"] == "SPY":
            order.filled_avg_price = None
            order._raw["filled_avg_price"] = None
            api.orders[order.id]["filled_avg_price"] = None
        return order

    monkeypatch.setattr(api, "submit_order", no_price_for_spy)
    monkeypatch.setattr(api, "get_order", lambda oid: api._order_ns(api.orders[oid]))
    frames = {s: make_featured_df(price=100, atr=1) for s in api.prices}
    result = run_cycle(make_ctx("stable", api, frames, decide=always("BUY"), db_path=db_path), api, **FAST)
    assert _symbols(api) == ["SPY"] and result["ready"] is False
    assert [o["status"] for o in ex.unverified_orders("stable", db_path)] == ["awaiting_fill_price"]


# ---------------------------------------------------------------------------
# R2: fill reports and positions are validated before they are trusted
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from core.logger import get_trades_full  # noqa: E402


def _pending_buy(db_path, qty=5):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    res = ex.submit_and_track(api, "stable", "SPY", "buy", qty, 100, "test", wait=False, db_path=db_path)
    assert res.status == "new"
    return api, res.order_id


def _reconcile(api, db_path):
    report = {}
    still = ex.reconcile_open_orders(api, "stable", db_path, report=report)
    return still, report


def test_filled_report_with_the_quantity_field_absent_keeps_the_reservation(db_path):
    api, oid = _pending_buy(db_path)
    api.get_order = lambda _: SimpleNamespace(id=oid, status="filled", filled_avg_price="100")   # no filled_qty at all
    still, report = _reconcile(api, db_path)
    assert report["unverified"] and [o["status"] for o in still] == [ex.INCONSISTENT_FILL]
    assert portfolio.available_budget("stable", db_path) == pytest.approx(500)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 0


def test_unfilled_cancellation_is_not_a_contradiction(db_path):
    api, oid = _pending_buy(db_path)
    api.cancel_pending(oid)                          # "canceled" with a readable "0.0" filled
    still, report = _reconcile(api, db_path)
    assert still == [] and report["unverified"] == []
    assert portfolio.available_budget("stable", db_path) == pytest.approx(1000)


def test_quarantined_order_books_normally_once_the_broker_reports_consistently(db_path):
    api, oid = _pending_buy(db_path)
    api.orders[oid].update(status="filled", filled_qty=50, filled_avg_price=100)       # overfill: quarantined
    _reconcile(api, db_path)
    _reconcile(api, db_path)
    api.orders[oid].update(status="filled", filled_qty=5, filled_avg_price=100)        # fresh, consistent evidence
    still, report = _reconcile(api, db_path)
    assert still == [] and report["unverified"] == []
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(5)
    assert portfolio.get_strategy_state("stable", db_path)["cash_budget"] == pytest.approx(500)
    flagged = [r for r in get_trades_full("stable", db_path) if r["status"] == ex.INCONSISTENT_FILL]
    assert len(flagged) == 1                         # journaled once, not every cycle


@pytest.mark.parametrize("report", [dict(status="filled", filled_qty=None), dict(status="filled", filled_qty="0"),
                                    dict(status="filled", filled_qty="50"), dict(status="filled", filled_qty="nan")],
                         ids=["absent", "zero", "overfill", "nan"])
def test_immediate_path_books_nothing_from_an_untrustworthy_report(db_path, monkeypatch, report):
    api = FakeAlpaca(prices={"SPY": 100})
    submit = api.submit_order

    def reply(**kwargs):
        order = submit(**kwargs)
        return SimpleNamespace(id=order.id, filled_avg_price="100", **report)

    monkeypatch.setattr(api, "submit_order", reply)
    res = ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "x", wait=False, db_path=db_path)
    assert res.status == ex.INCONSISTENT_FILL and res.filled_qty == 0
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 0
    assert portfolio.available_budget("stable", db_path) == pytest.approx(500)        # reservation kept
    assert [o["status"] for o in ex.unverified_orders("stable", db_path)] == [ex.INCONSISTENT_FILL]


def test_a_quarantined_fill_cannot_be_released_while_the_broker_shows_an_unbooked_fill(db_path, monkeypatch):
    """Policy P-8: releasing would lose the fill; only a release matching what is booked passes."""
    api = FakeAlpaca(prices={"SPY": 100})
    submit = api.submit_order

    def reply(**kwargs):
        order = submit(**kwargs)
        return SimpleNamespace(id=order.id, status="filled", filled_qty="50", filled_avg_price="100")

    monkeypatch.setattr(api, "submit_order", reply)
    ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "x", wait=False, db_path=db_path)
    row = ex.unverified_orders("stable", db_path)[0]
    for broker_shows in (5, 50):
        with pytest.raises(ValueError, match="releasing would lose"):
            portfolio.release_order_manually(row["id"], broker_shows, db_path=db_path)
    assert [o["status"] for o in ex.unverified_orders("stable", db_path)] == [ex.INCONSISTENT_FILL]
    # An operator who sees nothing filled at the broker can release it (fourth-pass F-07).
    assert portfolio.release_order_manually(row["id"], 0, db_path=db_path)["status"] == ex.INCONSISTENT_FILL
    assert ex.unverified_orders("stable", db_path) == []


def test_partial_sells_book_each_increment_and_an_oversized_one_is_quarantined(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "seed", db_path=db_path, **FAST)
    api.fill_mode = "pending"
    sell = ex.submit_and_track(api, "stable", "SPY", "sell", 5, 100, "exit", wait=False, db_path=db_path)
    api.set_price("SPY", 110)
    api.fill_pending(sell.order_id, fraction=0.4)    # 2 sold @ 110
    _reconcile(api, db_path)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(3)
    api.set_price("SPY", 120)
    api.fill_pending(sell.order_id)                  # remaining 3 sold @ 120
    still, _ = _reconcile(api, db_path)
    assert still == [] and portfolio.get_position_qty("stable", "SPY", db_path) == 0
    assert portfolio.get_strategy_state("stable", db_path)["cash_budget"] == pytest.approx(1000 - 500 + 220 + 360)

    # A sell report larger than what the ledger still owns is never booked or closed.
    portfolio.record_order("stable", "SPY", "sell", 1, 120, "new", broker_order_id="ghost", db_path=db_path)
    api.get_order = lambda oid: SimpleNamespace(id=oid, status="partially_filled", filled_qty="1",
                                                filled_avg_price="120")
    still, report = _reconcile(api, db_path)
    assert [o["status"] for o in still] == [ex.INCONSISTENT_FILL] and report["unverified"]


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", None, "abc"])
def test_unreadable_position_quantity_is_unknown_everywhere(db_path, value):
    api = SimpleNamespace(get_position=lambda s: SimpleNamespace(qty=value, current_price="100"))
    assert ex.broker_position_qty(api, "SPY") == (None, False)
    assert ex.broker_quote(api, "SPY").status == "unknown"


def test_selling_on_a_non_finite_broker_position_is_refused(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100, "seed", db_path=db_path, **FAST)
    real = api.get_position
    api.get_position = lambda s: SimpleNamespace(**{**vars(real(s)), "qty": "nan"})
    res = ex.submit_and_track(api, "stable", "SPY", "sell", 1, 100, "exit", db_path=db_path, **FAST)
    assert res.status == "refused" and _symbols(api, "sell") == []
    assert portfolio.get_discrepancy_qty("stable", "SPY", db_path) == 0


@pytest.mark.parametrize("qty,avg", [("nan", "100"), ("inf", "100"), ("1", "nan")])
def test_adoption_never_books_non_finite_numbers(db_path, qty, avg):
    portfolio.ensure_strategy_state("stable", db_path)
    portfolio.adopt_position("stable", "SPY", float(qty), float(avg), db_path)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 0
    assert portfolio.get_strategy_state("stable", db_path)["cash_budget"] == pytest.approx(1000)


# ---------------------------------------------------------------------------
# R3: booked cost and order status stay consistent across retries
# ---------------------------------------------------------------------------

def test_final_report_revising_a_booked_price_is_quarantined_not_absorbed(db_path):
    api, oid = _pending_buy(db_path)
    api.fill_pending(oid, fraction=0.4)                      # 2 @ 100 booked, order still working
    _reconcile(api, db_path)
    # Canceled after the partial fill, and the FINAL report revises those 2 shares to 101:
    # no later report can absorb it, so the order is kept open for a human.
    api.orders[oid].update(status="canceled", filled_avg_price=101)
    still, report = _reconcile(api, db_path)
    assert [o["status"] for o in still] == [ex.INCONSISTENT_FILL] and report["unverified"]
    assert portfolio.get_position("stable", "SPY", db_path)[:2] == (pytest.approx(2), pytest.approx(100))
    assert portfolio.order_state(1, db_path)[2] == pytest.approx(100)


def test_interim_revision_never_overwrites_the_booked_average(db_path):
    api, oid = _pending_buy(db_path)
    api.fill_pending(oid, fraction=0.4)                      # 2 @ 100 booked
    _reconcile(api, db_path)
    api.orders[oid]["filled_avg_price"] = 101                # revision, no new shares
    _reconcile(api, db_path)
    assert portfolio.order_state(1, db_path)[2] == pytest.approx(100)
    api.orders[oid].update(status="filled", filled_qty=5, filled_avg_price=106)
    _reconcile(api, db_path)
    assert portfolio.get_strategy_state("stable", db_path)["cash_budget"] == pytest.approx(1000 - 530)


def test_stale_snapshot_cannot_reopen_a_canceled_order(db_path):
    api, oid = _pending_buy(db_path)
    stale, early = portfolio.open_orders("stable", "SPY", db_path)[0], api.get_order(oid)
    api.cancel_pending(oid)
    _reconcile(api, db_path)
    assert portfolio.open_orders("stable", db_path=db_path) == []
    assert ex._apply_order_state("stable", stale, early, db_path)[0] == "canceled"
    assert portfolio.open_orders("stable", db_path=db_path) == []
    assert portfolio.available_budget("stable", db_path) == pytest.approx(1000)


def test_same_quantity_status_change_is_detected(db_path):
    """A quantity-only check cannot see new(0) -> inconsistent_fill(0); the status check can."""
    api, oid = _pending_buy(db_path)
    stale = portfolio.open_orders("stable", "SPY", db_path)[0]           # status "new", 0 filled
    api.orders[oid].update(status="filled", filled_qty=0, filled_avg_price=100)
    _reconcile(api, db_path)                                             # -> inconsistent_fill, 0 filled
    old_report = SimpleNamespace(id=oid, status="canceled", filled_qty="0", filled_avg_price=None)
    ex._apply_order_state("stable", stale, old_report, db_path)
    assert [o["status"] for o in portfolio.open_orders("stable", db_path=db_path)] == [ex.INCONSISTENT_FILL]
    assert portfolio.available_budget("stable", db_path) == pytest.approx(500)


def test_a_second_worker_reconciling_mid_submission_is_never_overwritten(db_path, monkeypatch):
    """Concurrent writers, deterministic: another worker books the fill by client id
    between the broker accepting the order and submit_and_track recording it."""
    api = FakeAlpaca(prices={"SPY": 100})
    submit = api.submit_order

    def accept_then_other_worker_reconciles(**kwargs):
        order = submit(**kwargs)
        ex.reconcile_open_orders(api, "stable", db_path)        # finds the "submitting" row by client id
        return order

    monkeypatch.setattr(api, "submit_order", accept_then_other_worker_reconciles)
    res = ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "x", db_path=db_path, **FAST)
    assert res.filled_qty == 0                                   # this call booked nothing itself
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(5)    # booked exactly once
    assert portfolio.get_strategy_state("stable", db_path)["cash_budget"] == pytest.approx(500)
    assert portfolio.open_orders("stable", db_path=db_path) == []
    assert portfolio.order_state(1, db_path)[0] == "filled"


def test_a_restarted_reconciler_resumes_from_the_stored_row(db_path):
    api, oid = _pending_buy(db_path)
    api.fill_pending(oid, fraction=0.4)
    _reconcile(api, db_path)                                     # first process books 2
    stale = dict(portfolio.open_orders("stable", "SPY", db_path)[0], filled_qty=0.0, status="new")
    # A second process holding a pre-fill snapshot of the row tries to book the same 2 shares.
    ex._apply_order_state("stable", stale, api.get_order(oid), db_path)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(2)
    api.fill_pending(oid)
    _reconcile(api, db_path)                                     # a fresh reconciliation finishes it
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(5)
    assert portfolio.open_orders("stable", db_path=db_path) == []


# ---------------------------------------------------------------------------
# R4: the watchdog stays meaningful while the broker is rate-limiting
# ---------------------------------------------------------------------------

from core import ratelimit  # noqa: E402
from core.config import WATCHDOG_HANG_SECONDS  # noqa: E402
from core.ratelimit import RateLimiter, RateLimitWaitExceeded  # noqa: E402
from tests.fakes import FakeAPIError  # noqa: E402
from tests.outage_sim import SimClock, simulate  # noqa: E402


def test_penalty_saturates_and_resets_after_a_success():
    clock = [0.0]
    lim = RateLimiter("test", 150, clock=lambda: clock[0])
    delays = [lim.penalize() for _ in range(2000)]
    assert delays[:3] == [60, 120, 240] and max(delays) == lim.cooldown_max
    lim.success()
    assert lim.penalize() == 60                      # a successful request starts the doubling again


def test_a_request_whose_wait_would_exceed_the_bound_is_not_sent(monkeypatch):
    import requests
    from paper_trading.alpaca_paper import GuardedSession
    from core.resilience import classify_exception, RATE_LIMITED
    sent = []
    monkeypatch.setattr(requests.Session, "request", lambda *a, **k: sent.append(a))
    clock = [0.0]
    lim = RateLimiter("alpaca", 150, clock=lambda: clock[0], sleep=lambda dt: clock.__setitem__(0, clock[0] + dt),
                      cooldown_max=10_000)
    lim.penalize(5000)                               # far beyond MAX_SINGLE_WAIT_SECONDS
    with pytest.raises(RateLimitWaitExceeded) as e:
        GuardedSession(limiter=lim).request("GET", "https://example.invalid/v2/orders/1")
    assert sent == [] and clock[0] == 0.0            # gave up at once, sent nothing
    assert classify_exception(e.value) == RATE_LIMITED


def _three_pending(db_path):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100, "IWM": 100}, fill_mode="pending")
    for sym in api.prices:
        ex.submit_and_track(api, "stable", sym, "buy", 1, 100, "seed", wait=False, db_path=db_path)
    return api


def test_a_rate_limited_pass_stops_early_and_every_order_gets_its_turn(db_path):
    api = _three_pending(db_path)
    looked_up = []

    def throttled(order_id):
        looked_up.append(api.orders[order_id]["symbol"])
        raise FakeAPIError("too many requests", 429)

    api.get_order = throttled
    for _ in range(3):
        report = {}
        still = ex.reconcile_open_orders(api, "stable", db_path, report=report)
        assert len(still) == 3 and len(report["unverified"]) == 3 and len(report["deferred"]) == 2
    assert sorted(looked_up) == ["IWM", "QQQ", "SPY"]           # one lookup per pass, each order once
    assert ex.submit_and_track(api, "stable", "DIA", "buy", 1, 100, "x", db_path=db_path).status == "refused"


def _storm(db_path, storm_until, hang_after=None, stop_at=None, duration=6 * 3600):
    """Three orders filled at the broker; every lookup goes through a real limiter on simulated time,
    and the broker answers 429 (Retry-After 300) until `storm_until`."""
    api = _three_pending(db_path)
    for oid in list(api.orders):
        api.fill_pending(oid)
    clock, hooks = SimClock(), {}
    lim = RateLimiter("alpaca", 150, clock=clock.monotonic, sleep=lambda dt: hooks["sleep"](dt))
    real_get = api.get_order

    def get_order(order_id):
        if not lim.acquire(hooks["stop"]):
            raise ratelimit.ShutdownRequested("stopping")
        if hang_after is not None and clock.t >= hang_after:
            while not hooks["stop"].is_set():          # blocked in a read with no timeout: a real hang
                hooks["sleep"](60)
            raise ratelimit.ShutdownRequested("stopping")
        if clock.t < storm_until:
            lim.penalize(300)
            raise FakeAPIError("too many requests", 429)
        lim.success()
        return real_get(order_id)

    api.get_order = get_order
    ctx = make_ctx("stable", api, {s: None for s in api.prices}, db_path=db_path, cycle_sleep=60)

    def tick(t):
        if stop_at is not None and t >= stop_at:
            hooks["stop"].set()

    res = simulate(ctx, api, clock, duration, db_path, hooks=hooks, on_tick=tick)
    return api, clock, res


def test_rate_limit_storm_never_trips_the_watchdog_and_recovers(db_path):
    api, clock, res = _storm(db_path, storm_until=2 * 3600)
    assert not res.watchdog_failures
    assert res.max_heartbeat_age <= ratelimit.MAX_SINGLE_WAIT_SECONDS + 120
    for sym in ("SPY", "QQQ", "IWM"):                            # every fill booked once the storm ended
        assert portfolio.get_position_qty("stable", sym, db_path) == pytest.approx(1)
    assert portfolio.open_orders("stable", db_path=db_path) == []
    assert res.heartbeats[-1][2] == 1                            # ready again at the end
    assert any(status == "DEGRADED" for t, status, _r, _d in res.heartbeats if t < 2 * 3600)
    assert getattr(ratelimit._LOCAL, "progress", None) is None   # the callback did not outlive the loop


def test_a_genuine_hang_during_a_rate_limit_storm_is_still_detected(db_path):
    api, clock, res = _storm(db_path, storm_until=10 * 3600, hang_after=1200)
    failures = res.watchdog_failures
    assert failures and failures[0][2] == ["stable"]
    last_alive = max(t for t, *_ in res.heartbeats if t <= 1200 + ratelimit.MAX_SINGLE_WAIT_SECONDS)
    assert failures[0][0] <= last_alive + WATCHDOG_HANG_SECONDS + 600


def test_sigterm_during_a_rate_limit_wait_stops_promptly(db_path):
    api, clock, res = _storm(db_path, storm_until=10 * 3600, stop_at=150)
    assert not res.watchdog_failures
    assert clock.t < 150 + 60                                    # returned within the next chunk
    assert res.log[-1].endswith("stopped cleanly")


# ---------------------------------------------------------------------------
# R5: held positions stay protected on a malformed frame; exits are reported as they are
# ---------------------------------------------------------------------------

from strategies.common import evaluate_risk, fire_kill_switch  # noqa: E402


def _held_spy(db_path, qty=1, **api_kw):
    api = FakeAlpaca(prices={"SPY": 100}, **api_kw)
    ex.submit_and_track(api, "stable", "SPY", "buy", qty, 100, "seed", db_path=db_path, **FAST)
    return api


def _bad_close(value):
    frame = make_featured_df(price=100)
    frame.loc[frame.index[-1], "close"] = value
    return frame


def test_partial_protective_exit_is_reported_as_partial_and_finished_later(db_path, capsys):
    api = _held_spy(db_path, qty=2)
    api.set_price("SPY", 90)
    api.fill_mode, api.partial_fraction = "partial", 0.5
    tick = itertools.count(0, 30)                     # simulated clock: the fill wait times out at once
    ctx = make_ctx("stable", api, {"SPY": _bad_close(float("nan"))}, db_path=db_path,
                   exec_kw=dict(FAST, clock_fn=lambda: next(tick)))
    assert run_cycle(ctx, api, **FAST)["tickers"]["SPY"] == "emergency-exit"
    out = capsys.readouterr().out
    assert "partially closed: sold 1.0, still holding 1.0" in out and "closed SPY" not in out
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(1)
    # The rest fills at the broker; the stop then finishes the position.
    oid = [o for o in api.orders if api.orders[o]["side"] == "sell"][0]
    api.fill_pending(oid)
    api.fill_mode = "fill"
    run_cycle(ctx, api, **FAST)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 0


def test_a_rejected_stop_is_retried_next_cycle_despite_the_attempt_marker(db_path):
    api = _held_spy(db_path)
    api.set_price("SPY", 90)
    api.fill_mode = "reject"
    ctx = make_ctx("stable", api, {"SPY": _bad_close(0.0)}, db_path=db_path)
    run_cycle(ctx, api, **FAST)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 1
    api.fill_mode = "fill"
    run_cycle(ctx, api, **FAST)                           # same bar, marker says SELL: the stop still runs
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 0
    assert _symbols(api, "sell") == ["SPY", "SPY"]


def test_invalid_close_without_a_usable_broker_quote_does_nothing(db_path):
    api = _held_spy(db_path)
    api.fail_get_position = TimeoutError("position lookup timed out")
    ctx = make_ctx("stable", api, {"SPY": _bad_close(float("nan"))}, db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert result["tickers"]["SPY"] == "bad-price"
    assert _symbols(api, "sell") == [] and portfolio.get_position_qty("stable", "SPY", db_path) == 1


@pytest.mark.parametrize("bad", [float("nan"), 0.0, -1.0, float("inf")])
def test_no_discretionary_decision_runs_on_a_malformed_frame(db_path, bad):
    api = FakeAlpaca(prices={"SPY": 100})
    decisions = []

    def decide(*args):
        decisions.append(args[1])
        return always("BUY")(*args)

    ctx = make_ctx("stable", api, {"SPY": _bad_close(bad)}, decide=decide, db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert result["tickers"]["SPY"] == "bad-price" and decisions == [] and api.submitted == []


def test_kill_switch_reports_only_confirmed_closes(db_path):
    api = FakeAlpaca(prices={"SPY": 500.0, "QQQ": 100.0})
    ex.submit_and_track(api, "stable", "SPY", "buy", 0.4, 500.0, "x", db_path=db_path, **FAST)
    ex.submit_and_track(api, "stable", "QQQ", "buy", 1, 100.0, "x", db_path=db_path, **FAST)
    alerts = []
    ctx = make_ctx("stable", api, {"SPY": None, "QQQ": None}, db_path=db_path,
                   alert=lambda **kw: alerts.append(kw["message"]))
    marks = {"SPY": 100.0, "QQQ": 100.0}
    evaluate_risk(ctx, marks, verify_mark=lambda s: marks[s])
    risk = evaluate_risk(ctx, marks, verify_mark=lambda s: marks[s])
    assert risk.kill_now
    api.set_price("SPY", 100.0)
    real_submit = api.submit_order

    def reject_qqq(**kw):
        if kw["symbol"] == "QQQ":
            raise FakeAPIError("order rejected by broker", 403)
        return real_submit(**kw)

    api.submit_order = reject_qqq
    fire_kill_switch(ctx, api, risk, marks)
    reason = get_trades_full("stable", db_path)[-1]["reason"]
    assert "1 of 2 own positions confirmed closed; still open: ['QQQ']" in reason
    assert "still open: ['QQQ']" in alerts[-1]


# ---------------------------------------------------------------------------
# R6: the symbol check and the reservation are one transaction, on both sides
# ---------------------------------------------------------------------------

import os                                                     # noqa: E402
import subprocess                                             # noqa: E402
import sys                                                    # noqa: E402
import threading                                              # noqa: E402
from concurrent.futures import ThreadPoolExecutor             # noqa: E402


def _race(api, monkeypatch, *calls):
    """Runs the submit calls on separate threads, all past the early checks before any reserves."""
    gate = threading.Barrier(len(calls), timeout=5)
    original = ex.broker_position_qty

    def at_position_lookup(*args, **kw):
        gate.wait()
        return original(*args, **kw)

    monkeypatch.setattr(ex, "broker_position_qty", at_position_lookup)
    with ThreadPoolExecutor(max_workers=len(calls)) as workers:
        futures = [workers.submit(c) for c in calls]
        return [f.result(timeout=10) for f in futures]


def _live_orders(strategy, symbol, db_path):
    return portfolio.open_orders(strategy, symbol, db_path)


def test_concurrent_buy_and_sell_of_one_symbol_submit_only_one(db_path, monkeypatch):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 2, 100.0, "entry", db_path=db_path, **FAST)
    api.fill_mode = "pending"
    before = len(api.submitted)
    results = _race(api, monkeypatch,
                    lambda: ex.submit_and_track(api, "stable", "SPY", "sell", 2, 100.0, "exit",
                                                wait=False, db_path=db_path),
                    lambda: ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100.0, "add",
                                                wait=False, db_path=db_path))
    assert len(api.submitted) == before + 1
    refused = [r for r in results if r.status == "refused"]
    assert len(refused) == 1 and "already has an open SPY" in refused[0].message
    assert len(_live_orders("stable", "SPY", db_path)) == 1
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(2.0)


def test_two_concurrent_exits_submit_one_sell(db_path, monkeypatch):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 2, 100.0, "entry", db_path=db_path, **FAST)
    api.fill_mode = "pending"
    sell = lambda: ex.submit_and_track(api, "stable", "SPY", "sell", 2, 100.0, "stop", wait=False, db_path=db_path)
    results = _race(api, monkeypatch, sell, sell)
    assert _symbols(api, "sell") == ["SPY"]
    assert [r.status for r in results].count("refused") == 1
    # The one live sell still completes normally once the broker fills it.
    api.fill_pending(_live_orders("stable", "SPY", db_path)[0]["broker_order_id"])
    ex.reconcile_open_orders(api, "stable", db_path)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(0.0)


def test_a_sell_sized_from_a_stale_read_never_takes_another_strategys_shares(db_path, monkeypatch):
    """
    Shared account: stable holds 2 SPY, risky1 holds 3. A second stable worker
    reads the ledger and the broker while stable still holds 2, then a first
    worker's exit fills. The late sell must be refused in its reservation:
    at the broker it would succeed, against risky1's shares.
    """
    api = FakeAlpaca(prices={"SPY": 50})
    ex.submit_and_track(api, "stable", "SPY", "buy", 2, 50.0, "entry", db_path=db_path, **FAST)
    ex.submit_and_track(api, "risky1", "SPY", "buy", 3, 50.0, "entry", db_path=db_path, **FAST)
    assert api.positions["SPY"]["qty"] == pytest.approx(5.0)
    original = ex.broker_position_qty
    fired = []

    def first_exit_lands_in_between(*args, **kw):
        seen = original(*args, **kw)
        if not fired:
            fired.append(None)                       # the first exit's own lookup passes straight through
            fired[0] = ex.submit_and_track(api, "stable", "SPY", "sell", 2, 50.0, "first exit",
                                           db_path=db_path, **FAST)
        return seen

    monkeypatch.setattr(ex, "broker_position_qty", first_exit_lands_in_between)
    late = ex.submit_and_track(api, "stable", "SPY", "sell", 2, 50.0, "second exit", db_path=db_path, **FAST)
    assert fired[0].status == "filled"
    assert late.status == "refused" and "ledger now holds 0" in late.message
    assert _symbols(api, "sell") == ["SPY"]
    assert api.positions["SPY"]["qty"] == pytest.approx(3.0)
    assert portfolio.get_position_qty("risky1", "SPY", db_path) == pytest.approx(3.0)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(0.0)


def test_an_unknown_outcome_recorded_mid_submission_still_stops_the_entry(db_path, monkeypatch):
    """R1 + R6: a lost acknowledgement written by another worker after this one's early check."""
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    original = ex.broker_position_qty

    def other_worker_loses_an_ack(*args, **kw):
        portfolio.record_order("stable", "QQQ", "buy", 1, 100.0, "unresolved", client_order_id="sq-other",
                               db_path=db_path)
        return original(*args, **kw)

    monkeypatch.setattr(ex, "broker_position_qty", other_worker_loses_an_ack)
    res = ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100.0, "entry", db_path=db_path, **FAST)
    assert res.status == "refused" and "unknown broker outcome" in res.message
    assert api.submitted == []
    assert portfolio.open_orders("stable", "SPY", db_path) == []


def test_an_unknown_outcome_on_another_symbol_never_blocks_an_exit(db_path):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 2, 100.0, "entry", db_path=db_path, **FAST)
    portfolio.record_order("stable", "QQQ", "buy", 1, 100.0, "unresolved", client_order_id="sq-lost",
                           db_path=db_path)
    api.get_order_by_client_order_id = lambda cid: (_ for _ in ()).throw(TimeoutError("lookup timed out"))
    res = ex.submit_and_track(api, "stable", "SPY", "sell", 2, 100.0, "stop", db_path=db_path, **FAST)
    assert res.status == "filled"
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(0.0)


def test_a_refused_reservation_writes_nothing(db_path):
    portfolio.ensure_strategy_state("stable", db_path)
    first, _ = portfolio.reserve_buy_order("stable", "SPY", 1, 100.0, client_order_id="a", db_path=db_path,
                                           exclusive_symbol=True)
    assert first is not None
    cash_left = portfolio.available_budget("stable", db_path)
    with pytest.raises(portfolio.OrderConflict):
        portfolio.reserve_buy_order("stable", "SPY", 1, 100.0, client_order_id="b", db_path=db_path,
                                    exclusive_symbol=True)
    with pytest.raises(portfolio.OrderConflict):
        portfolio.reserve_sell_order("stable", "SPY", 1, 100.0, client_order_id="c", db_path=db_path)
    assert [o["client_order_id"] for o in portfolio.open_orders("stable", db_path=db_path)] == ["a"]
    assert portfolio.available_budget("stable", db_path) == pytest.approx(cash_left)
    # Other symbols are unaffected; the default (direct budget callers) is unchanged.
    assert portfolio.reserve_buy_order("stable", "QQQ", 1, 100.0, client_order_id="d", db_path=db_path,
                                       exclusive_symbol=True)[0] is not None
    assert portfolio.reserve_buy_order("stable", "SPY", 1, 100.0, client_order_id="e", db_path=db_path)[0] is not None


_PROCESS_WORKER = r"""
import os, sys, time
sys.path.insert(0, os.getcwd())
from core import execution as ex
from tests.fakes import FakeAlpaca
db, tag, meet, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
original = ex.broker_position_qty

def rendezvous(*args, **kw):
    open(os.path.join(meet, tag), "w").close()
    deadline = time.monotonic() + 30
    while len(os.listdir(meet)) < n and time.monotonic() < deadline:
        time.sleep(0.01)
    return original(*args, **kw)

ex.broker_position_qty = rendezvous
api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
res = ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100, "same signal", wait=False, db_path=db)
print(res.status, len(api.submitted))
"""


def test_separate_processes_never_both_submit_one_symbol(db_path, tmp_path):
    """Two bot processes on one database: every worker passes its early check before any reserves."""
    portfolio.ensure_strategy_state("stable", db_path)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    meet = tmp_path / "meet"
    meet.mkdir()
    n = 4
    env = dict(os.environ, SINGHQUANT_DB_PATH=db_path)
    procs = [subprocess.Popen([sys.executable, "-c", _PROCESS_WORKER, db_path, f"p{i}", str(meet), str(n)],
                              cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for i in range(n)]
    outs = [p.communicate(timeout=120) for p in procs]
    assert all(p.returncode == 0 for p in procs), [o[1][-800:] for o in outs]
    lines = [o[0].strip().splitlines()[-1].split() for o in outs]
    assert sum(int(submitted) for _status, submitted in lines) == 1
    assert [status for status, _n in lines].count("refused") == n - 1
    assert len(portfolio.open_orders("stable", "SPY", db_path)) == 1
    assert portfolio.available_budget("stable", db_path) == pytest.approx(
        portfolio.get_strategy_state("stable", db_path)["cash_budget"] - 100.0)


# ---------------------------------------------------------------------------
# R7: what counts as an outage, and what counts as recovery
# ---------------------------------------------------------------------------

import requests                                               # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer   # noqa: E402
from polygon.exceptions import BadResponse                    # noqa: E402
from core.resilience import (classify_exception, SERVER_ERROR, TIMEOUT, AUTH,   # noqa: E402
                             RATE_LIMITED as RATE)
from tests.fakes import FakeAPIError as _FakeAPIError         # noqa: E402


def _raised_while_handling(outer, inner):
    try:
        try:
            raise inner
        except Exception:
            raise outer
    except Exception as e:
        return e


def _raised_from(outer, cause):
    try:
        raise outer from cause
    except Exception as e:
        return e


@pytest.mark.parametrize("exc", [
    KeyError("timeout"),
    AttributeError("'NoneType' object has no attribute 'timed out'"),
    TypeError("rate limit must be an int"),
    IndexError("connection reset index"),
    ZeroDivisionError("too many requests / 0"),
    # A programming error raised while handling a real outage is still a programming error.
    _raised_while_handling(KeyError("close"), requests.exceptions.ReadTimeout("read timed out")),
    _raised_while_handling(AttributeError("x"), _FakeAPIError("service unavailable", 503)),
    # A generic wrapper whose only "evidence" is a programming error's text.
    _raised_from(RuntimeError("fetch failed"), KeyError("timeout")),
], ids=["keyerror", "attributeerror", "typeerror", "indexerror", "zerodivision", "keyerror-during-timeout",
        "attributeerror-during-503", "wrapped-keyerror"])
def test_programming_errors_are_never_classified_as_outages(exc):
    assert classify_exception(exc) is None


@pytest.mark.parametrize("exc,expected", [
    (requests.exceptions.ReadTimeout("read timed out"), TIMEOUT),
    (_raised_while_handling(requests.exceptions.ReadTimeout("read timed out"), KeyError("x")), TIMEOUT),
    (Exception("HTTPSConnectionPool: Read timed out. (read timeout=10)"), TIMEOUT),
    (_FakeAPIError("read timed out", None), TIMEOUT),
    (RuntimeError("too many requests"), RATE),
    (BadResponse("<html>502 Bad Gateway</html>"), SERVER_ERROR),
    (BadResponse("<html><body>Please sign in to the hotel network</body></html>"), SERVER_ERROR),
    (BadResponse(""), SERVER_ERROR),
    (BadResponse("upstream connect error or disconnect/reset before headers"), SERVER_ERROR),
    (BadResponse('{"status":"ERROR","error":"You\'ve exceeded the maximum requests per minute"}'), RATE),
    # Polygon's own JSON error without a status stays unclassified (not an outage).
    (BadResponse('{"status":"ERROR","request_id":"x","error":"Invalid ticker"}'), None),
], ids=["requests-timeout", "timeout-during-keyerror", "sdk-text-timeout", "fake-sdk-timeout", "generic-429-text",
        "polygon-html-502", "captive-portal", "empty-body", "proxy-text", "polygon-json-429", "polygon-json-error"])
def test_external_failures_are_still_recognised(exc, expected):
    assert classify_exception(exc) == expected


class _Reply:
    """Local HTTP server on 127.0.0.1 returning one configured reply. No external host."""

    def __init__(self):
        self.reply = (200, "application/json", b'{"results":[],"status":"OK","resultsCount":0}')
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                status, ctype, body = outer.reply
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def polygon_reply(monkeypatch):
    """data.polygon_fetcher.get_historical_data wired to the local server through the real pool."""
    from polygon import RESTClient
    from core.ratelimit import RateLimiter
    import data.polygon_fetcher as pf
    srv = _Reply()
    limiter = RateLimiter("polygon", 1000)
    client = RESTClient(api_key="DUMMY-KEY-R7", base=srv.url, retries=0)
    client.client = pf._limited_pool(limiter, client.headers)
    monkeypatch.setitem(pf._CLIENTS, "DUMMY-KEY-R7", client)
    yield srv, limiter, lambda: pf.get_historical_data("SPY", "2026-01-01", "2026-12-18", api_key="DUMMY-KEY-R7")
    srv.httpd.shutdown()
    srv.httpd.server_close()


@pytest.mark.parametrize("status,ctype,body,expected", [
    (502, "text/html", b"<html>502 Bad Gateway</html>", SERVER_ERROR),
    (503, "application/json", b'{"status":"ERROR","error":"Service Unavailable"}', SERVER_ERROR),
    (401, "application/json", b'{"status":"NOT_AUTHORIZED","message":"Unknown API Key"}', AUTH),
    (429, "application/json", b'{"status":"ERROR","error":"slow down"}', RATE),
    (404, "application/json", b'{"status":"NOT_FOUND","message":"Not found"}', None),
], ids=["502-html", "503-json", "401", "429", "404"])
def test_the_fetcher_keeps_the_http_status_the_sdk_drops(polygon_reply, status, ctype, body, expected):
    from data.polygon_fetcher import MarketDataHTTPError
    srv, limiter, fetch = polygon_reply
    srv.reply = (status, ctype, body)
    with pytest.raises(MarketDataHTTPError) as e:
        fetch()
    assert e.value.status_code == status and isinstance(e.value.__cause__, BadResponse)
    assert classify_exception(e.value) == expected
    assert (limiter.cooling_down() > 0) == (status == 429)


def test_a_normal_reply_still_returns_data(polygon_reply):
    srv, _limiter, fetch = polygon_reply
    srv.reply = (200, "application/json",
                 b'{"results":[{"t":1766034000000,"o":1,"h":2,"l":0.5,"c":1.5,"v":10}],"status":"OK","resultsCount":1}')
    frame = fetch()
    assert list(frame["close"]) == [1.5]


def _scripted(script):
    """fetch_frame that returns (or raises) the current entry for each ticker."""
    def fetch(ticker):
        item = script[ticker]
        if isinstance(item, BaseException):
            raise item
        return item
    return fetch


def _market(ctx):
    return ctx.runtime["health"]["market_data"]


def test_a_market_data_outage_clears_only_when_usable_data_arrives(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    script = {"SPY": requests.exceptions.ReadTimeout("read timed out")}
    ctx = make_ctx("stable", api, {"SPY": None}, fetch_frame=_scripted(script), db_path=db_path)
    assert run_cycle(ctx, api, **FAST)["ready"] is False
    assert _market(ctx).failing
    # The provider answers again, but with nothing usable: no evidence of recovery.
    for nothing in (None, _bad_close(float("nan")), _bad_close(0.0), KeyError("close")):
        script["SPY"] = nothing
        assert run_cycle(ctx, api, **FAST)["ready"] is False
        assert _market(ctx).failing
    script["SPY"] = make_featured_df(price=100)
    result = run_cycle(ctx, api, **FAST)
    assert not _market(ctx).failing
    assert result["ready"] is True


def test_no_usable_frame_with_any_external_failure_is_an_outage(db_path):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    script = {"SPY": requests.exceptions.ReadTimeout("read timed out"), "QQQ": KeyError("close")}
    ctx = make_ctx("stable", api, {"SPY": None, "QQQ": None}, fetch_frame=_scripted(script), db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert _market(ctx).failing and result["ready"] is False
    assert result["market_data_failures"] == ["SPY"]


def test_partial_data_is_not_an_outage(db_path):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    script = {"SPY": requests.exceptions.ReadTimeout("read timed out"), "QQQ": make_featured_df(price=100)}
    ctx = make_ctx("stable", api, {"SPY": None, "QQQ": None}, fetch_frame=_scripted(script), db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert not _market(ctx).failing
    assert result["market_data_failures"] == ["SPY"]
