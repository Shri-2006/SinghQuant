"""
P-8 follow-up (review of b931d81): regression tests and controls for the four
fixes, beyond the reviewer's tests/test_p8_followup.py.

  1. Automatic fill handling applies the manual planner's status/quantity rules
     (portfolio.fill_report_problem): "filled" means the whole requested
     quantity, "rejected" means nothing filled. Buys and sells, at submission
     and at reconciliation. Genuine partial fills are unaffected.
  2. A dispute is cleared only by a FINAL broker report consistent with the
     order and with what is booked. A genuine new fill is still booked; if its
     report is not final the dispute stays open.
  3. A buy's price correction is allocated between realized P&L and the shares
     still held from the ledger's average-cost history; a history that cannot
     support that refuses with a specific message. The dry run, ledger,
     journal and position agree atomically.
  4. (documentation) plus the v1 -> v2 migration of a copy holding the six
     synthetic December 18 fills, run twice.

Offline: FakeAlpaca and temporary databases only.
"""
import random
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from core import execution as ex, logger, portfolio
from core.logger import get_trades_full, init_db, SCHEMA_VERSION
from tests.fakes import FakeAlpaca
from tests.test_engine import FAST
from tests.test_fourth_pass_dec18 import DEC18_STABLE, DEC18_RISKY1
from tests.test_p8_fill_disputes import _price_dispute, _dispute, _restart, _cash, _resolve
from tools import reconcile_order


def _position(db_path, symbol="SPY"):
    return portfolio.get_position("stable", symbol, db_path)[:2]


def _realized_total(db_path):
    """Realized P&L of every journal row that carries one (sells and resolutions)."""
    return sum(t["pnl"] or 0.0 for t in get_trades_full("stable", db_path))


def _events(db_path, event_type):
    with sqlite3.connect(db_path) as conn:
        return conn.execute("SELECT COUNT(*) FROM ledger_events WHERE event_type = ?", (event_type,)).fetchone()[0]


def _state(db_path, row_id):
    """Everything a refused resolution must leave unchanged."""
    with sqlite3.connect(db_path) as conn:
        trades = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
        events = conn.execute("SELECT COUNT(*) FROM ledger_events").fetchone()[0]
    return (_cash(db_path), _position(db_path), portfolio.order_state(row_id, db_path),
            _dispute(db_path, row_id)["state"], trades, events)


def _hold(api, db_path, qty=5, price=100, symbol="SPY"):
    """A plain, fully filled buy (the strategy holds `qty` @ `price` afterwards)."""
    api.fill_mode = "fill"
    api.set_price(symbol, price)
    res = ex.submit_and_track(api, "stable", symbol, "buy", qty, price, "setup", db_path=db_path, **FAST)
    assert res.filled_qty == pytest.approx(qty)


def _dispute_buy(api, db_path, requested=5, fraction=0.4, price=100, revised=101):
    """Like _price_dispute, on a given broker: `fraction` of the order booked @ price, then a
    final canceled report revises their average to `revised`."""
    api.fill_mode = "pending"
    api.set_price("SPY", price)
    oid = ex.submit_and_track(api, "stable", "SPY", "buy", requested, price, "entry", wait=False,
                              db_path=db_path).order_id
    api.fill_pending(oid, fraction=fraction)
    ex.reconcile_open_orders(api, "stable", db_path)
    api.orders[oid].update(status="canceled", filled_avg_price=revised)
    ex.reconcile_open_orders(api, "stable", db_path)
    row, = [o for o in ex.unverified_orders("stable", db_path)]
    return oid, row["id"]


def _sell(api, db_path, qty, price):
    api.fill_mode = "fill"
    api.set_price("SPY", price)
    res = ex.submit_and_track(api, "stable", "SPY", "sell", qty, price, "partial exit", db_path=db_path, **FAST)
    assert res.filled_qty == pytest.approx(qty), res


# ---------------------------------------------------------------------------
# 1. Shared status/quantity rules for automatic fill handling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", ["filled", "rejected"])
@pytest.mark.parametrize("phase", ["submit", "reconcile"])
def test_a_contradictory_sell_report_books_nothing_and_keeps_the_shares(db_path, status, phase):
    api = FakeAlpaca(prices={"SPY": 100})
    _hold(api, db_path, 5)
    cash = _cash(db_path)
    real_submit = api.submit_order

    def report(oid):
        return SimpleNamespace(id=oid, status=status, filled_qty="2", filled_avg_price="100")

    api.fill_mode = "pending"
    if phase == "submit":
        api.submit_order = lambda **kw: report(real_submit(**kw).id)
    res = ex.submit_and_track(api, "stable", "SPY", "sell", 5, 100, "exit", wait=False, db_path=db_path)
    if phase == "reconcile":
        api.get_order = report
        ex.reconcile_open_orders(api, "stable", db_path)
    assert _position(db_path) == pytest.approx((5, 100)) and _cash(db_path) == pytest.approx(cash)
    row, = ex.unverified_orders("stable", db_path)
    assert row["side"] == "sell" and row["status"] == "inconsistent_fill"
    d = _dispute(db_path, row["id"])
    assert d["broker_status"] == status and d["broker_qty"] == pytest.approx(2)      # the evidence is kept
    assert res.status == ("inconsistent_fill" if phase == "submit" else "new")


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("status,qty,final", [
    ("partially_filled", 2, "partially_filled"),
    ("canceled", 2, "canceled"),
    ("expired", 2, "expired"),
    ("filled", 5, "filled"),
    ("rejected", 0, "rejected"),
    ("canceled", 0, "canceled"),
])
def test_control_genuine_partial_and_complete_reports_still_book(db_path, side, status, qty, final):
    api = FakeAlpaca(prices={"SPY": 100})
    if side == "sell":
        _hold(api, db_path, 5)
    held_before, cash_before = _position(db_path)[0], _cash(db_path)
    api.fill_mode = "pending"
    ex.submit_and_track(api, "stable", "SPY", side, 5, 100, "entry", wait=False, db_path=db_path)
    api.get_order = lambda oid: SimpleNamespace(id=oid, status=status, filled_qty=str(qty),
                                                filled_avg_price="100" if qty else None)
    ex.reconcile_open_orders(api, "stable", db_path)
    sign = 1 if side == "buy" else -1
    assert _position(db_path)[0] == pytest.approx(held_before + sign * qty)
    assert _cash(db_path) == pytest.approx(cash_before - sign * qty * 100)
    with sqlite3.connect(db_path) as conn:
        statuses = [r[0] for r in conn.execute("SELECT status FROM orders WHERE side = ? ORDER BY id DESC LIMIT 1",
                                               (side,))]
    assert statuses == [final]
    assert portfolio.fill_disputes(db_path=db_path, include_resolved=True) == []


@pytest.mark.parametrize("qty,disputed", [(4.999999, False), (5.000004, False), (4.99, True), (5.01, True)])
def test_filled_quantity_is_compared_with_a_rounding_tolerance(db_path, qty, disputed):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", wait=False, db_path=db_path)
    api.get_order = lambda oid: SimpleNamespace(id=oid, status="filled", filled_qty=str(qty), filled_avg_price="100")
    ex.reconcile_open_orders(api, "stable", db_path)
    assert bool(ex.unverified_orders("stable", db_path)) is disputed
    assert _position(db_path)[0] == pytest.approx(0 if disputed else qty)


@pytest.mark.parametrize("status", ["filled", "canceled", "expired", "rejected"])
@pytest.mark.parametrize("qty", [0, 2, 5, 6])
def test_the_automatic_paths_and_the_manual_planner_apply_the_same_rules(db_path, status, qty):
    """Same verdict on every final status/quantity pair of a 5-share order."""
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", wait=False, db_path=db_path)
    real = api.get_order
    api.get_order = lambda oid: SimpleNamespace(id=oid, status="partially_filled", filled_qty=None,
                                                filled_avg_price=None)       # an unreadable report: a dispute
    ex.reconcile_open_orders(api, "stable", db_path)
    api.get_order = real
    row, = ex.unverified_orders("stable", db_path)
    automatic_refuses = ex._fill_contradiction(status, float(qty), 5) is not None
    try:
        portfolio.plan_fill_dispute_resolution(row["id"], status, qty, 100, allow_evidence_mismatch=True,
                                               db_path=db_path)
        manual_refuses = False
    except ValueError as e:
        assert any(m in str(e) for m in ("exceeds", "filled all", "rejected order filled nothing")), e
        manual_refuses = True
    assert automatic_refuses is manual_refuses


def test_a_contradictory_report_keeps_the_reservation_and_blocks_other_entries(db_path):
    api = FakeAlpaca(prices={"SPY": 100, "QQQ": 50}, fill_mode="pending")
    ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", wait=False, db_path=db_path)
    api.get_order = lambda oid: SimpleNamespace(id=oid, status="filled", filled_qty="2", filled_avg_price="100")
    ex.reconcile_open_orders(api, "stable", db_path)
    assert portfolio.available_budget("stable", db_path) == pytest.approx(1000 - 500)
    res = ex.submit_and_track(api, "stable", "QQQ", "buy", 1, 50, "entry", wait=False, db_path=db_path)
    assert res.status == "refused" and "unknown broker outcome" in res.message


# ---------------------------------------------------------------------------
# 2. Only a conclusive final report clears a dispute
# ---------------------------------------------------------------------------

def test_a_genuine_new_fill_is_booked_but_the_dispute_waits_for_a_final_report_across_a_restart(db_path):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    oid = ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", wait=False, db_path=db_path).order_id
    real = api.get_order
    api.get_order = lambda o: SimpleNamespace(id=o, status="partially_filled", filled_qty=None, filled_avg_price=None)
    ex.reconcile_open_orders(api, "stable", db_path)
    api.get_order = real
    row, = ex.unverified_orders("stable", db_path)
    api.fill_pending(oid, fraction=0.6)                       # 3 @ 100, still working
    report = {}
    ex.reconcile_open_orders(api, "stable", db_path, report=report)
    assert _position(db_path) == pytest.approx((3, 100)) and _cash(db_path) == pytest.approx(700)
    assert portfolio.order_state(row["id"], db_path)[0] == "inconsistent_fill" and row["id"] in report["unverified"]
    assert _dispute(db_path, row["id"])["state"] == "open"
    # the unfilled balance (2 shares) stays reserved while the dispute is open
    assert portfolio.available_budget("stable", db_path) == pytest.approx(700 - 200)
    api = _restart(api)
    api.fill_pending(oid)                                     # the remaining 2: filled 5 @ 100
    for _ in range(3):
        ex.reconcile_open_orders(api, "stable", db_path)
    d = _dispute(db_path, row["id"])
    assert d["state"] == "resolved_auto"
    assert _position(db_path) == pytest.approx((5, 100)) and _cash(db_path) == pytest.approx(500)
    seen = [(e["source"], e["broker_status"], e["broker_qty"]) for e in d["evidence"]]
    assert seen == [("broker_report", "partially_filled", None), ("broker_report", "partially_filled", 3.0),
                    ("broker_report", "filled", 5.0)]
    resolved = [t for t in get_trades_full("stable", db_path) if t["status"] == "dispute_resolved"]
    assert len(resolved) == 1


def test_repeated_stale_reports_keep_a_complete_counted_history_then_the_final_report_resolves_once(db_path):
    api, oid, row = _price_dispute(db_path)
    for status in ["partially_filled"] * 3 + ["unknown"] * 2 + ["partially_filled"]:
        api.orders[oid].update(status=status, filled_qty=2, filled_avg_price=100)
        ex.reconcile_open_orders(api, "stable", db_path)
        api = _restart(api)
    d = _dispute(db_path, row)
    assert d["state"] == "open"
    history = [(e["broker_status"], e["times_seen"]) for e in d["evidence"]]
    assert history == [("canceled", 1), ("partially_filled", 3), ("unknown", 2), ("partially_filled", 1)]
    api.orders[oid].update(status="canceled", filled_qty=2, filled_avg_price=100)
    for _ in range(2):
        ex.reconcile_open_orders(api, "stable", db_path)
    assert _dispute(db_path, row)["state"] == "resolved_auto"
    assert len([t for t in get_trades_full("stable", db_path) if t["status"] == "dispute_resolved"]) == 1


def test_a_stale_report_does_not_stop_a_protective_exit_of_a_settled_disputed_buy(db_path):
    api, oid, row = _price_dispute(db_path)
    api.orders[oid].update(status="partially_filled", filled_qty=2, filled_avg_price=100)
    ex.reconcile_open_orders(api, "stable", db_path)
    api.orders[oid].update(status="canceled", filled_avg_price=101)          # the broker's own final state again
    _sell(api, db_path, 2, 80)
    assert _position(db_path)[0] == 0 and _dispute(db_path, row)["state"] == "open"


# ---------------------------------------------------------------------------
# 3. Allocation of a buy's price correction from the average-cost history
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("revised", [101, 99], ids=["up", "down"])
@pytest.mark.parametrize("sold", [0, 1, 2], ids=["none-sold", "one-sold", "all-sold"])
def test_a_price_correction_is_split_between_held_cost_and_realized_pnl(db_path, revised, sold):
    api = FakeAlpaca(prices={"SPY": 100})
    _oid, row = _dispute_buy(api, db_path, revised=revised)
    if sold:
        _sell(api, db_path, sold, 80)
    correction = 2 * (revised - 100)
    dry = portfolio.plan_fill_dispute_resolution(row, "canceled", 2, revised, db_path=db_path)
    plan = _resolve(row, "canceled", 2, revised, db_path)
    assert {k: plan[k] for k in portfolio._PLAN_FIGURES} == {k: dry[k] for k in portfolio._PLAN_FIGURES}
    held = 2 - sold
    assert plan["cash_adjustment"] == pytest.approx(-correction)
    assert plan["realized_adjustment"] == pytest.approx(-correction * sold / 2)
    assert _position(db_path) == pytest.approx((held, revised) if held else (0, 0))
    journal, = [t for t in get_trades_full("stable", db_path) if t["status"] == "dispute_resolved_manual"]
    assert (journal["pnl"] or 0.0) == pytest.approx(plan["realized_adjustment"])


def test_a_correction_with_older_holdings_in_the_position(db_path):
    api = FakeAlpaca(prices={"SPY": 90})
    _hold(api, db_path, 3, 90)                                 # 3 @ 90 before the disputed order
    _oid, row = _dispute_buy(api, db_path)                     # + 2 @ 100 booked, corrected to 101
    _sell(api, db_path, 1, 80)                                 # 1 of 5 sold
    plan = _resolve(row, "canceled", 2, 101, db_path)
    # booked pool 5 @ 94, corrected 5 @ 94.4: the sale of 1/5 carried 0.4 of the 2 dollars
    assert plan["realized_adjustment"] == pytest.approx(-0.4) and plan["cash_adjustment"] == pytest.approx(-2)
    assert _position(db_path) == pytest.approx((4, 94.4))


@pytest.mark.parametrize("sold_before", [0, 1])
def test_a_correction_with_a_later_purchase(db_path, sold_before):
    """The entry gate normally prevents a purchase while a dispute is open; one booked
    anyway (an older row, a manual adoption) must not take a share of the correction."""
    api, _oid, row = _price_dispute(db_path)
    if sold_before:
        _sell(api, db_path, 1, 80)
    portfolio.apply_fill("stable", "SPY", "buy", 3, 90, broker_order_id="later-purchase", db_path=db_path)
    plan = _resolve(row, "canceled", 2, 101, db_path)
    if sold_before:   # 1 @ 101 left of the order, + 3 @ 90
        assert plan["realized_adjustment"] == pytest.approx(-1)
        assert _position(db_path) == pytest.approx((4, (101 + 270) / 4))
    else:             # 2 @ 101 + 3 @ 90
        assert plan["realized_adjustment"] == pytest.approx(0)
        assert _position(db_path) == pytest.approx((5, (202 + 270) / 5))
    assert plan["cash_adjustment"] == pytest.approx(-2)


def test_unbooked_shares_are_added_at_the_broker_price_when_nothing_was_sold_since(db_path):
    api, _oid, row = _price_dispute(db_path)
    plan = _resolve(row, "canceled", 3, 101, db_path, allow_evidence_mismatch=True)
    assert plan["qty_adjustment"] == pytest.approx(1) and plan["cash_adjustment"] == pytest.approx(-103)
    assert plan["realized_adjustment"] == pytest.approx(0) and _position(db_path) == pytest.approx((3, 101))


def _write_off_one(db_path):
    portfolio.write_off("stable", "SPY", 1, 80, "test write-off", db_path=db_path)


def _tamper_average(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE positions SET avg_entry_price = 97 WHERE strategy = 'stable' AND symbol = 'SPY'")


def _drop_fill_event(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM ledger_events WHERE event_type = 'FILL' AND broker_order_id = 'ord-1'")


@pytest.mark.parametrize("damage,args,match", [
    (_write_off_one, ("canceled", 2, 101), "WRITE_OFF_DRIFT"),
    (_tamper_average, ("canceled", 2, 101), "replays to|records an average"),
    (_drop_fill_event, ("canceled", 2, 101), "fill events in the ledger"),
    (None, ("canceled", 3, 101), "never booked and filled at a time the ledger does not record"),
], ids=["write-off", "tampered-average", "missing-fill-event", "unbooked-after-a-sale"])
def test_a_history_that_cannot_support_an_allocation_keeps_the_dispute_open(db_path, damage, args, match):
    api, _oid, row = _price_dispute(db_path)
    _sell(api, db_path, 1, 80)
    if damage is not None:
        damage(db_path)
    before = _state(db_path, row)
    with pytest.raises(ValueError, match=match) as e:
        _resolve(row, *args, db_path, allow_evidence_mismatch=True)
    assert "dispute stays open" in str(e.value)
    assert _state(db_path, row) == before


def test_sell_proceeds_corrections_are_realized_and_unbooked_sold_shares_leave_at_average_cost(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    _hold(api, db_path, 5)
    api.fill_mode = "pending"
    api.set_price("SPY", 110)
    oid = ex.submit_and_track(api, "stable", "SPY", "sell", 5, 110, "exit", wait=False, db_path=db_path).order_id
    api.fill_pending(oid, fraction=0.4)                        # 2 sold @ 110 booked
    ex.reconcile_open_orders(api, "stable", db_path)
    api.orders[oid].update(status="canceled", filled_avg_price=111)
    ex.reconcile_open_orders(api, "stable", db_path)
    row, = ex.unverified_orders("stable", db_path)
    plan = _resolve(row["id"], "canceled", 3, 111, db_path, allow_evidence_mismatch=True)
    # +2 on the 2 booked sales, +333 for 1 more sold; that share cost 100
    assert plan["cash_adjustment"] == pytest.approx(2 + 111) and plan["realized_adjustment"] == pytest.approx(2 + 11)
    assert _position(db_path) == pytest.approx((2, 100))


def test_unbooked_sold_shares_refuse_after_a_later_purchase(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    _hold(api, db_path, 5)
    api.fill_mode = "pending"
    api.set_price("SPY", 110)
    oid = ex.submit_and_track(api, "stable", "SPY", "sell", 5, 110, "exit", wait=False, db_path=db_path).order_id
    api.fill_pending(oid, fraction=0.4)
    ex.reconcile_open_orders(api, "stable", db_path)
    api.orders[oid].update(status="canceled", filled_avg_price=111)
    ex.reconcile_open_orders(api, "stable", db_path)
    row, = ex.unverified_orders("stable", db_path)
    portfolio.apply_fill("stable", "SPY", "buy", 1, 90, broker_order_id="later-purchase", db_path=db_path)
    before = _state(db_path, row["id"])
    with pytest.raises(ValueError, match="changed the average cost after the order was submitted"):
        _resolve(row["id"], "canceled", 3, 111, db_path, allow_evidence_mismatch=True)
    assert _state(db_path, row["id"]) == before


def test_a_sale_and_a_resolution_give_the_same_result_in_either_order(tmp_path):
    results = []
    for order in ("sale-first", "resolution-first"):
        db = str(tmp_path / f"{order}.db")
        init_db(db)
        api, _oid, row = _price_dispute(db)
        if order == "sale-first":
            _sell(api, db, 1, 80)
            _resolve(row, "canceled", 2, 101, db)
        else:
            _resolve(row, "canceled", 2, 101, db)
            _sell(api, db, 1, 80)
        results.append((round(_cash(db), 9), tuple(round(x, 9) for x in _position(db)), round(_realized_total(db), 9)))
    assert results[0] == results[1] == (round(1000 - 200 - 2 + 80, 9), (1.0, 101.0), -21.0)


def test_competing_writers_a_concurrent_sale_and_resolution_always_balance(tmp_path):
    """A sale and a resolution race (random head starts, so both orders occur); the
    database serialises them and the result is the same whichever commits first."""
    rng, orders = random.Random(18), set()
    for i in range(24):
        db = str(tmp_path / f"race{i}.db")
        init_db(db)
        _api, _oid, row = _price_dispute(db)
        barrier, errors = threading.Barrier(2), []
        delays = (rng.uniform(0, 0.02), rng.uniform(0, 0.02))

        def sale():
            barrier.wait()
            time.sleep(delays[0])
            portfolio.apply_fill("stable", "SPY", "sell", 1, 80, broker_order_id=f"sale-{i}", db_path=db)

        def resolution():
            barrier.wait()
            time.sleep(delays[1])
            try:
                _resolve(row, "canceled", 2, 101, db)
            except Exception as e:      # pragma: no cover - reported below
                errors.append(e)

        threads = [threading.Thread(target=sale), threading.Thread(target=resolution)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert _cash(db) == pytest.approx(1000 - 200 - 2 + 80)
        assert _position(db) == pytest.approx((1, 101))
        with sqlite3.connect(db) as conn:
            kinds = [r[0] for r in conn.execute("SELECT event_type FROM ledger_events WHERE id > 1 ORDER BY id")]
            realized = [float(r[0].split("realized=")[1].split()[0]) for r in conn.execute(
                "SELECT extra FROM ledger_events WHERE extra LIKE '%realized=%' ORDER BY id")]
        orders.add(tuple(kinds))
        assert sum(realized) == pytest.approx(-21)
    assert orders == {("FILL", "DISPUTE_RESOLUTION"), ("DISPUTE_RESOLUTION", "FILL")}, orders


def test_two_concurrent_resolutions_apply_once(db_path):
    _api, _oid, row = _price_dispute(db_path)
    barrier, outcomes = threading.Barrier(2), []

    def resolve():
        barrier.wait()
        try:
            _resolve(row, "canceled", 2, 101, db_path)
            outcomes.append("applied")
        except (ValueError, portfolio.FillAlreadyApplied):
            outcomes.append("refused")

    threads = [threading.Thread(target=resolve) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(outcomes) == ["applied", "refused"]
    assert _cash(db_path) == pytest.approx(1000 - 202) and _events(db_path, "DISPUTE_RESOLUTION") == 1
    assert len([t for t in get_trades_full("stable", db_path) if t["status"] == "dispute_resolved_manual"]) == 1


def test_a_plan_that_changed_since_the_dry_run_is_refused(db_path):
    api, _oid, row = _price_dispute(db_path)
    dry = portfolio.plan_fill_dispute_resolution(row, "canceled", 2, 101, db_path=db_path)
    _sell(api, db_path, 1, 80)                     # another writer, between the dry run and the confirmation
    before = _state(db_path, row)
    with pytest.raises(ValueError, match="changed since the dry run"):
        _resolve(row, "canceled", 2, 101, db_path, expected=dry)
    assert _state(db_path, row) == before
    fresh = portfolio.plan_fill_dispute_resolution(row, "canceled", 2, 101, db_path=db_path)
    assert _resolve(row, "canceled", 2, 101, db_path, expected=fresh)["realized_adjustment"] == pytest.approx(-1)


def test_the_tool_refuses_when_the_ledger_changes_between_its_plan_and_its_write(db_path, monkeypatch, capsys):
    api, _oid, row = _price_dispute(db_path)
    real_plan = portfolio.plan_fill_dispute_resolution

    def plan_then_a_sale(*a, **kw):
        plan = real_plan(*a, **kw)
        _sell(api, db_path, 1, 80)
        return plan

    monkeypatch.setattr(portfolio, "plan_fill_dispute_resolution", plan_then_a_sale)
    args = ["resolve", str(row), "--broker-status", "canceled", "--broker-filled-qty", "2", "--broker-avg-price", "101",
            "--operator", "owner", "--note", "fills page", "--confirm"]
    assert reconcile_order.main(args, db_path=db_path) == 1
    assert "changed since the dry run" in capsys.readouterr().out
    assert _dispute(db_path, row)["state"] == "open" and _events(db_path, "DISPUTE_RESOLUTION") == 0


def test_a_crash_before_the_journal_row_rolls_the_whole_resolution_back_and_a_retry_applies_once(db_path,
                                                                                                monkeypatch):
    api, _oid, row = _price_dispute(db_path)
    _sell(api, db_path, 1, 80)
    dry = portfolio.plan_fill_dispute_resolution(row, "canceled", 2, 101, db_path=db_path)
    before = _state(db_path, row)

    def crash(*a, **kw):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(portfolio, "log_trade", crash)
    with pytest.raises(sqlite3.OperationalError):
        _resolve(row, "canceled", 2, 101, db_path, expected=dry)
    assert _state(db_path, row) == before
    monkeypatch.undo()
    plan = _resolve(row, "canceled", 2, 101, db_path, expected=dry)
    assert (plan["realized_adjustment"], plan["cash_adjustment"]) == pytest.approx((-1, -2))
    with pytest.raises(ValueError, match="not disputed"):
        _resolve(row, "canceled", 2, 101, db_path)
    assert _events(db_path, "DISPUTE_RESOLUTION") == 1 and _position(db_path) == pytest.approx((1, 101))


# ---------------------------------------------------------------------------
# Migration: a copied v1 database with the six December 18 fills, migrated twice
# ---------------------------------------------------------------------------

def test_a_v1_copy_with_six_december_18_fills_migrates_twice_without_changing_history(tmp_path):
    db = str(tmp_path / "v1-copy.db")
    init_db(db)
    for strategy, fills in (("stable", DEC18_STABLE), ("risky1", DEC18_RISKY1)):
        for sym, qty, px in fills:
            portfolio.apply_fill(strategy, sym, "buy", qty, px, broker_order_id=f"dec18-{sym}", db_path=db)
            logger.log_trade(strategy, sym, "BUY", px, qty, reason="synthetic Dec 18 fill", status="filled",
                             filled_qty=qty, filled_avg_price=px, db_path=db)
    with sqlite3.connect(db) as conn:     # make it a version-1 file: the version-2 tables did not exist
        conn.executescript("DROP TABLE fill_dispute_evidence; DROP TABLE fill_disputes; PRAGMA user_version = 1;")

    def snapshot():
        with sqlite3.connect(db) as conn:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                                                 "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            return {t: conn.execute(f'SELECT * FROM "{t}" ORDER BY rowid').fetchall() for t in tables}, \
                conn.execute("PRAGMA user_version").fetchone()[0]

    history, version = snapshot()
    assert version == 1 and len(history["trades"]) == 6 and len(history["positions"]) == 6
    assert len(history["ledger_events"]) == 6
    for _ in range(2):
        init_db(db)
        after, version = snapshot()
        assert version == SCHEMA_VERSION == 2
        assert {t: after[t] for t in history} == history           # every historical row unchanged
        assert after["fill_disputes"] == [] and after["fill_dispute_evidence"] == []
    assert portfolio.get_strategy_state("stable", db)["cash_budget"] == pytest.approx(0.10768960000004313, abs=1e-9)
