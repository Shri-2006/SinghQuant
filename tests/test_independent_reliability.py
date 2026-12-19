"""Offline review of 0ea5f1b. Run inside tests/ so conftest.py applies.

These probes include positive controls and proposed safety properties.
No real broker, production database, clock delays or model artifacts required.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from core import execution as ex, portfolio
from core.logger import db_connection
from tests.conftest import make_featured_df
from tests.fakes import FakeAlpaca
from tests.test_engine import make_ctx, always, FAST
from strategies.common import run_cycle


def pending(db_path):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    res = ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100,
                              "test", wait=False, db_path=db_path)
    assert res.status == "new"
    return api, res.order_id


def test_no_second_entry_after_lost_ack_in_same_cycle(db_path, monkeypatch):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 100})
    submit = api.submit_order

    def lose_first_ack(**kwargs):
        order = submit(**kwargs)
        if kwargs["symbol"] == "SPY":
            raise TimeoutError("response lost after acceptance")
        return order

    def offline(client_order_id):
        raise TimeoutError("lookup offline")

    monkeypatch.setattr(api, "submit_order", lose_first_ack)
    monkeypatch.setattr(api, "get_order_by_client_order_id", offline)
    frames = {s: make_featured_df(price=100, atr=1) for s in api.prices}
    ctx = make_ctx("stable", api, frames, decide=always("BUY"), db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert portfolio.open_orders("stable", "SPY", db_path)
    assert ([o["symbol"] for o in api.submitted], result["ready"]) == (["SPY"], False)


def test_concurrent_submissions_have_one_symbol_reservation(db_path, monkeypatch):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    # Both workers have passed the early open-order check before either reserves.
    gate = Barrier(2, timeout=3)
    original = ex.broker_position_qty

    def at_position_lookup(*args, **kw):
        gate.wait()
        return original(*args, **kw)

    monkeypatch.setattr(ex, "broker_position_qty", at_position_lookup)

    def place():
        return ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100,
                                   "same signal", wait=False, db_path=db_path)

    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(place) for _ in range(2)]
        for future in futures:
            future.result(timeout=6)
    assert len(api.submitted) == 1


def test_unchanged_quantity_price_revision_preserves_cost(db_path):
    api, oid = pending(db_path)
    api.fill_pending(oid, fraction=0.4)
    ex.reconcile_open_orders(api, "stable", db_path)
    # Intermediate, inconsistent broker snapshot. No additional shares traded.
    api.orders[oid]["filled_avg_price"] = 101
    ex.reconcile_open_orders(api, "stable", db_path)
    api.orders[oid].update(status="filled", filled_qty=5, filled_avg_price=106)
    ex.reconcile_open_orders(api, "stable", db_path)
    # Either quarantine the inconsistency or reconcile to exactly 5 * 106.
    opened = portfolio.open_orders("stable", "SPY", db_path)
    if opened:
        assert opened[0]["status"] == "inconsistent_fill"
    else:
        cash = portfolio.get_strategy_state("stable", db_path)["cash_budget"]
        assert 1000 - cash == pytest.approx(530)


def test_stale_no_delta_snapshot_cannot_reopen_terminal_order(db_path):
    api, oid = pending(db_path)
    stale = portfolio.open_orders("stable", "SPY", db_path)[0]
    early = api.get_order(oid)
    api.fill_pending(oid)
    ex.reconcile_open_orders(api, "stable", db_path)
    assert not portfolio.open_orders("stable", "SPY", db_path)
    ex._apply_order_state("stable", stale, early, db_path)
    assert not portfolio.open_orders("stable", "SPY", db_path)


@pytest.mark.parametrize("qty", [None, "", 0])
def test_filled_order_without_credible_quantity_keeps_reservation(db_path, qty):
    api, oid = pending(db_path)
    api.orders[oid].update(status="filled", filled_qty=qty, filled_avg_price=100)
    # Deliver literal null and empty values without FakeAlpaca's str conversion.
    api.get_order = lambda _: SimpleNamespace(id=oid, status="filled",
                                               filled_qty=qty, filled_avg_price=100)
    report = {}
    ex.reconcile_open_orders(api, "stable", db_path, report=report)
    assert (bool(report["unverified"]), portfolio.available_budget("stable", db_path)) == (True, 500)


def test_overfill_does_not_create_fictitious_inventory(db_path):
    api, oid = pending(db_path)
    api.orders[oid].update(status="filled", filled_qty=50, filled_avg_price=100)
    report = {}
    ex.reconcile_open_orders(api, "stable", db_path, report=report)
    assert (portfolio.get_position_qty("stable", "SPY", db_path), bool(report["unverified"])) == (0, True)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_position_is_unknown_to_both_checks(value):
    api = SimpleNamespace(get_position=lambda s: SimpleNamespace(qty=value, current_price="100"))
    _, authoritative = ex.broker_position_qty(api, "SPY")
    quote = ex.broker_quote(api, "SPY")
    assert (authoritative, quote.status) == (False, "unknown")


def test_rejected_stop_does_not_claim_closed(db_path, capsys):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100, "seed", db_path=db_path, **FAST)
    api.set_price("SPY", 90)
    api.fill_mode = "reject"
    ctx = make_ctx("stable", api, {"SPY": None}, db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert len(api.submitted) == 2 and api.submitted[-1]["side"] == "sell"
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 1
    # An attempted SELL may legitimately be recorded for anti-churn.
    assert "closed SPY" not in capsys.readouterr().out, result["tickers"]


@pytest.mark.parametrize("bad_price", [float("nan"), 0.0])
def test_stop_still_runs_on_valid_broker_quote_if_close_is_invalid(db_path, bad_price):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100, "seed", db_path=db_path, **FAST)
    api.set_price("SPY", 90)
    frame = make_featured_df(price=100)
    frame.loc[frame.index[-1], "close"] = bad_price
    ctx = make_ctx("stable", api, {"SPY": frame}, db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert result["risk"].accepted_marks["SPY"] == 90
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 0, result["tickers"]


def test_no_false_release_when_reconciliation_cannot_apply_sell(db_path):
    # Corrupt broker response or imported order with a missing ledger position.
    api = FakeAlpaca(prices={"SPY": 100})
    portfolio.ensure_strategy_state("stable", db_path)
    portfolio.record_order("stable", "SPY", "sell", 1, 100, "new",
                           broker_order_id="sell-1", db_path=db_path)
    api.get_order = lambda _: SimpleNamespace(id="sell-1", status="filled",
                                              filled_qty="1", filled_avg_price="100")
    report = {}
    ex.reconcile_open_orders(api, "stable", db_path, report=report)
    with db_connection(db_path, readonly=True) as conn:
        stored = conn.execute("SELECT status, filled_qty FROM orders").fetchone()
    assert (bool(report["unverified"]), portfolio.is_open_status(stored[0]), stored[1]) == (True, True, 0)


def test_opaque_polygon_outage_cannot_report_ready(db_path):
    # polygon-api-client 1.16.3 raises BadResponse(body) without the HTTP status.
    from polygon.exceptions import BadResponse
    api = FakeAlpaca(prices={"SPY": 100})

    def error(_):
        raise BadResponse("<html>502 Bad Gateway</html>")

    ctx = make_ctx("stable", api, {"SPY": None}, fetch_frame=error, db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert result["ready"] is False, result["market_data_failures"]


def test_real_programming_error_named_timeout_does_not_hide_from_watchdog():
    from core.resilience import classify_exception

    assert classify_exception(KeyError("timeout")) is None


def test_backoff_remains_bounded_during_a_long_429_streak():
    from core.ratelimit import RateLimiter

    clock = [0.0]
    limiter = RateLimiter("test", 150, clock=lambda: clock[0])
    for _ in range(1100):
        delay = limiter.penalize()
        assert 0 < delay <= limiter.cooldown_max
        clock[0] += delay
    assert limiter.penalties == 1100


def test_seven_pending_lookups_under_shared_429_do_not_trigger_watchdog(db_path, monkeypatch):
    """Use real strategy, simulated time, guarded HTTP session and fake 429 replies."""
    import requests
    from core.ratelimit import RateLimiter
    from alpaca_trade_api.rest import REST
    from paper_trading.alpaca_paper import harden_client
    from tests.outage_sim import SimClock, simulate

    symbols = ["SPY", "QQQ", "AAPL", "MSFT", "DIA", "IWM", "AMZN"]
    api = FakeAlpaca(prices={s: 100 for s in symbols})
    for sym in symbols:
        portfolio.record_order("stable", sym, "buy", 0.1, 100, "new",
                               broker_order_id="pending-" + sym, db_path=db_path)
    clock, hooks = SimClock(), {}
    limiter = RateLimiter("alpaca", 150, clock=clock.monotonic, sleep=lambda dt: hooks["sleep"](dt))
    # Real SDK order lookup. Mock its HTTP transport before any request.
    # Leave clock and all other broker behavior on the fake.
    def throttle(*args, **kwargs):
        response = requests.Response()
        response.status_code = 429
        response.headers["Retry-After"] = "300"
        response._content = b'{"code":42910000,"message":"Too many requests"}'
        return response

    monkeypatch.setattr(requests.Session, "request", throttle)
    client = harden_client(REST("dummy", "dummy", "https://example.invalid"),
                           "dummy", limiter=limiter)

    def lookup(oid):
        client._session.stop_event = hooks["stop"]
        return client.get_order(oid)

    monkeypatch.setattr(api, "get_order", lookup)
    ctx = make_ctx("stable", api, {s: None for s in symbols}, db_path=db_path, cycle_sleep=60)
    res = simulate(ctx, api, clock, 7200, db_path, hooks=hooks)
    assert not res.watchdog_failures, res.verdicts[:1]


def test_control_normal_cumulative_fill_books_correct_total(db_path):
    api, oid = pending(db_path)
    api.fill_pending(oid, fraction=0.4)
    ex.reconcile_open_orders(api, "stable", db_path)
    api.orders[oid].update(status="filled", filled_qty=5, filled_avg_price=106)
    ex.reconcile_open_orders(api, "stable", db_path)
    assert not portfolio.open_orders("stable", "SPY", db_path)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 5
    assert portfolio.get_strategy_state("stable", db_path)["cash_budget"] == pytest.approx(470)


def test_control_stop_runs_without_a_frame(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 1, 100, "seed", db_path=db_path, **FAST)
    api.set_price("SPY", 90)
    ctx = make_ctx("stable", api, {"SPY": None}, db_path=db_path)
    run_cycle(ctx, api, **FAST)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 0
    assert [o["side"] for o in api.submitted] == ["buy", "sell"]


def test_control_known_lookup_failure_before_cycle_blocks_other_entry(db_path, monkeypatch):
    api, _ = pending(db_path)
    api.set_price("QQQ", 100)

    def offline(oid):
        raise TimeoutError("lookup offline")

    monkeypatch.setattr(api, "get_order", offline)
    ctx = make_ctx("stable", api, {"QQQ": make_featured_df(price=100, atr=1)},
                   decide=always("BUY"), db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert [o["symbol"] for o in api.submitted] == ["SPY"]
    assert result["ready"] is False
