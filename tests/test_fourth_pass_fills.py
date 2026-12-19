"""
Fourth pass: partial-fill accounting, idempotent reconciliation and hostile
broker values (F-07, F-11). Scenarios 8-14, 22, 23, 33 of the assignment.

Brokers report CUMULATIVE fills: filled_qty is everything filled so far and
filled_avg_price the average over all of it. The ledger must book only the
new quantity, at the price of the new quantity.
"""
import threading

import pytest

from core import portfolio
from core.execution import (submit_and_track, reconcile_open_orders, has_open_order, _apply_order_state,
                            _incremental_fill_price, INCONSISTENT_FILL)
from core.logger import db_connection
from tests.fakes import FakeAlpaca, FakeAPIError


def fast_clock():
    t = [0.0]

    def clock():
        t[0] += 100.0
        return t[0]
    return clock


NOW = dict(sleep_fn=lambda s: None, clock_fn=fast_clock())


def _pending_buy(api, db_path, qty=5.0, price=100.0, symbol="AAPL"):
    api.set_price(symbol, price)
    res = submit_and_track(api, "stable", symbol, "buy", qty, price, "test", db_path=db_path, **NOW)
    assert res.status in ("new", "accepted", "pending_new")
    return res.order_id


def _cash(db_path):
    return portfolio.get_strategy_state("stable", db_path)["cash_budget"]


# --------------------------------------------------------------------------- 8
def test_partial_fills_book_the_true_incremental_cost(db_path):
    """2 @ 100 then 3 @ 110 = cumulative 5 @ 106: the ledger must book $530, not $518."""
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    cash0 = _cash(db_path)
    oid = _pending_buy(api, db_path)
    api.fill_pending(oid, fraction=0.4)                       # 2 @ 100
    reconcile_open_orders(api, "stable", db_path)
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == pytest.approx(2.0)
    api.set_price("AAPL", 110.0)
    api.fill_pending(oid)                                     # the remaining 3 @ 110
    assert api.orders[oid]["filled_avg_price"] == pytest.approx(106.0)
    reconcile_open_orders(api, "stable", db_path)
    qty, avg, _ = portfolio.get_position("stable", "AAPL", db_path)
    assert qty == pytest.approx(5.0)
    assert avg == pytest.approx(106.0)
    assert cash0 - _cash(db_path) == pytest.approx(530.0)
    fills = portfolio.list_ledger_events("stable", "AAPL", event_type=portfolio.EVENT_FILL, db_path=db_path)
    assert [round(e["price"], 6) for e in fills] == [100.0, 110.0]


def test_partial_fill_first_booked_by_submit_then_completed_by_reconcile(db_path):
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="partial", partial_fraction=0.4)
    cash0 = _cash(db_path)
    res = submit_and_track(api, "stable", "AAPL", "buy", 5.0, 100.0, "test", db_path=db_path, **NOW)
    assert res.status == "partially_filled"
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == pytest.approx(2.0)
    api.set_price("AAPL", 110.0)
    api.fill_pending(res.order_id)
    reconcile_open_orders(api, "stable", db_path)
    assert cash0 - _cash(db_path) == pytest.approx(530.0)
    assert portfolio.get_position("stable", "AAPL", db_path)[1] == pytest.approx(106.0)
    assert not has_open_order(api, "stable", "AAPL", db_path)


def test_partial_sell_fills_book_true_proceeds_and_realized_pnl(db_path):
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="fill")
    submit_and_track(api, "stable", "AAPL", "buy", 5.0, 100.0, "entry", db_path=db_path, **NOW)
    cash_after_buy = _cash(db_path)
    api.fill_mode = "pending"
    api.set_price("AAPL", 120.0)
    res = submit_and_track(api, "stable", "AAPL", "sell", 5.0, 120.0, "exit", db_path=db_path, **NOW)
    api.fill_pending(res.order_id, fraction=0.4)              # 2 @ 120
    reconcile_open_orders(api, "stable", db_path)
    api.set_price("AAPL", 130.0)
    api.fill_pending(res.order_id)                            # 3 @ 130 -> cumulative 5 @ 126
    reconcile_open_orders(api, "stable", db_path)
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == 0.0
    assert _cash(db_path) - cash_after_buy == pytest.approx(630.0)
    sells = [e for e in portfolio.list_ledger_events("stable", "AAPL", event_type=portfolio.EVENT_FILL, db_path=db_path)
             if e["qty_delta"] < 0]
    realized = sum(float(e["extra"].split("=")[1]) for e in sells)
    assert realized == pytest.approx(130.0)


def test_incremental_price_helper():
    assert _incremental_fill_price(0.0, None, 5.0, 106.0) == pytest.approx(106.0)
    assert _incremental_fill_price(2.0, 100.0, 5.0, 106.0) == pytest.approx(110.0)
    assert _incremental_fill_price(2.0, 100.0, 5.0, 30.0) is None        # implies a negative price
    assert _incremental_fill_price(5.0, 100.0, 5.0, 100.0) is None       # nothing new


# --------------------------------------------------------------------------- 9 / 22
def test_repeated_reconciliation_books_each_fill_once(db_path):
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    oid = _pending_buy(api, db_path)
    api.fill_pending(oid, fraction=0.4)
    for _ in range(5):
        reconcile_open_orders(api, "stable", db_path)
    api.fill_pending(oid)
    for _ in range(5):
        reconcile_open_orders(api, "stable", db_path)
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == pytest.approx(5.0)
    assert len(portfolio.list_ledger_events("stable", "AAPL", event_type=portfolio.EVENT_FILL, db_path=db_path)) == 2


def test_stale_order_snapshot_cannot_book_a_fill_twice(db_path):
    """Two reconcilers read the order row before either booked: only one may book (compare-and-set)."""
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    oid = _pending_buy(api, db_path)
    api.fill_pending(oid)
    snapshot = portfolio.open_orders("stable", db_path=db_path)[0]       # both "processes" read this
    border = api.get_order(oid)
    _apply_order_state("stable", snapshot, border, db_path)
    _apply_order_state("stable", snapshot, border, db_path)              # the second, with stale data
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == pytest.approx(5.0)
    assert len(portfolio.list_ledger_events("stable", "AAPL", event_type=portfolio.EVENT_FILL, db_path=db_path)) == 1


def test_concurrent_reconciliation_threads_book_once(db_path):
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0, "MSFT": 400.0}, fill_mode="pending")
    o1 = _pending_buy(api, db_path, symbol="AAPL")
    o2 = _pending_buy(api, db_path, qty=1.0, price=400.0, symbol="MSFT")
    api.fill_pending(o1)
    api.fill_pending(o2)
    barrier, errors = threading.Barrier(6), []

    def worker():
        try:
            barrier.wait()
            reconcile_open_orders(api, "stable", db_path)
        except Exception as e:          # pragma: no cover - reported below
            errors.append(e)
    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == pytest.approx(5.0)
    assert portfolio.get_position_qty("stable", "MSFT", db_path) == pytest.approx(1.0)
    assert len(portfolio.list_ledger_events("stable", event_type=portfolio.EVENT_FILL, db_path=db_path)) == 2


# --------------------------------------------------------------------------- 23
def test_out_of_order_lower_cumulative_report_never_unbooks(db_path):
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    oid = _pending_buy(api, db_path)
    api.fill_pending(oid, fraction=0.6)                       # 3 booked
    reconcile_open_orders(api, "stable", db_path)
    api.orders[oid]["filled_qty"] = 2.0                       # a stale, older response
    reconcile_open_orders(api, "stable", db_path)
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == pytest.approx(3.0)
    assert has_open_order(api, "stable", "AAPL", db_path)
    api.orders[oid]["status"] = "canceled"                    # terminal AND contradicts the ledger
    report = {}
    reconcile_open_orders(api, "stable", db_path, report=report)
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == pytest.approx(3.0)
    rows = portfolio.open_orders("stable", db_path=db_path)
    assert [r["status"] for r in rows] == [INCONSISTENT_FILL]  # kept open for a human, entries gated
    assert report["unverified"] == [rows[0]["id"]]


def test_contradictory_cumulative_price_books_nothing(db_path):
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    oid = _pending_buy(api, db_path)
    api.fill_pending(oid, fraction=0.4)
    reconcile_open_orders(api, "stable", db_path)                        # 2 @ 100
    api.orders[oid].update(filled_qty=5.0, filled_avg_price=30.0, status="filled")   # implies 3 @ -16.67
    reconcile_open_orders(api, "stable", db_path)
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == pytest.approx(2.0)
    assert [r["status"] for r in portfolio.open_orders("stable", db_path=db_path)] == [INCONSISTENT_FILL]


# --------------------------------------------------------------------------- 33
@pytest.mark.parametrize("qty,price", [
    ("nan", "100"), ("inf", "100"), ("-1", "100"), ("abc", "100"),
    ("5", "nan"), ("5", "inf"), ("5", "-100"), ("5", "0"), ("5", "abc"),
])
def test_invalid_broker_numbers_are_never_booked(db_path, qty, price):
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    cash0 = _cash(db_path)
    oid = _pending_buy(api, db_path)
    api.orders[oid].update(filled_qty=qty, filled_avg_price=price, status="filled")
    api._order_ns = lambda o: __import__("types").SimpleNamespace(
        id=o["id"], status=o["status"], filled_qty=o["filled_qty"], filled_avg_price=o["filled_avg_price"],
        client_order_id=o.get("client_order_id"), symbol=o["symbol"])
    report = {}
    still = reconcile_open_orders(api, "stable", db_path, report=report)
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == 0.0
    assert _cash(db_path) == pytest.approx(cash0)
    assert len(still) == 1 and report["unverified"] == [still[0]["id"]]   # open, and entries gated


def test_apply_fill_refuses_non_finite_values(db_path):
    for q, p in ((float("nan"), 100.0), (1.0, float("nan")), (float("inf"), 100.0)):
        with pytest.raises(ValueError):
            portfolio.apply_fill("stable", "AAPL", "buy", q, p, db_path=db_path)
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == 0.0


# --------------------------------------------------------------------------- F-07
def test_bare_http_404_does_not_close_an_order(db_path):
    """A proxy / wrong-route 404 is not Alpaca saying 'order not found'."""
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    _pending_buy(api, db_path)
    api.fail_get_order = FakeAPIError("404 Client Error: Not Found for url: https://proxy.example/v2/orders/x", 404)
    api.get_order_by_client_order_id = lambda cid: (_ for _ in ()).throw(api.fail_get_order)
    report = {}
    still = reconcile_open_orders(api, "stable", db_path, report=report)
    assert len(still) == 1 and report["unverified"]
    assert portfolio.open_orders("stable", db_path=db_path)[0]["status"] == "unresolved"


def test_alpaca_coded_not_found_closes_an_acknowledged_order(db_path):
    class AlpacaNotFound(Exception):
        code = 40410000
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    _pending_buy(api, db_path)
    api.fail_get_order = AlpacaNotFound("order not found")
    api.get_order_by_client_order_id = lambda cid: (_ for _ in ()).throw(AlpacaNotFound("order not found"))
    assert reconcile_open_orders(api, "stable", db_path) == []
    with db_connection(db_path) as conn:
        assert conn.execute("SELECT status FROM orders").fetchone()[0] == "unknown_at_broker"


def test_unresolved_order_keeps_its_budget_reservation_through_a_long_outage(db_path):
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    before = portfolio.available_budget("stable", db_path)
    oid = _pending_buy(api, db_path)
    api.fail_get_order = FakeAPIError("503 service unavailable", 503)
    with db_connection(db_path) as conn:
        conn.execute("UPDATE orders SET submitted_at = '2020-01-01T00:00:00'")
    report = {}
    reconcile_open_orders(api, "stable", db_path, report=report)
    assert report["stale"] and report["unverified"]
    assert before - portfolio.available_budget("stable", db_path) == pytest.approx(500.0)
    # the broker filled it during the outage: it is booked when the broker answers again
    api.fail_get_order = None
    api.fill_pending(oid)
    reconcile_open_orders(api, "stable", db_path)
    assert portfolio.get_position_qty("stable", "AAPL", db_path) == pytest.approx(5.0)
    assert before - portfolio.available_budget("stable", db_path) == pytest.approx(500.0)
