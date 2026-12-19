"""
Owner policy P-8: disputed (contradictory) broker fills.

Complements tests/test_owner_policies.py (the reviewer's acceptance tests,
kept unchanged). Covers: the dispute record and its evidence surviving
not-found answers, failed lookups, reports without a price, status changes
and process restarts (in-process and in separate interpreters); automatic
recovery on consistent evidence, exactly once; the audited manual
resolution (unbooked shares, price corrections, buys and sells), its
refusals and its atomicity; protective exits while a dispute is open; and
the schema 1 -> 2 migration. Offline: FakeAlpaca, temporary databases.
"""
import json
import os
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest

from core import execution as ex, portfolio
from core.logger import get_trades_full, init_db, SCHEMA_VERSION
from tests.fakes import FakeAlpaca, FakeAPIError
from tests.test_engine import make_ctx, FAST
from strategies.common import run_cycle
from tools import reconcile_order

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _price_dispute(db_path, side_qty=5):
    """2 of 5 SPY booked @ 100; the final (canceled) report revises their average to 101."""
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    res = ex.submit_and_track(api, "stable", "SPY", "buy", side_qty, 100, "entry", wait=False, db_path=db_path)
    oid = res.order_id
    api.fill_pending(oid, fraction=0.4)
    ex.reconcile_open_orders(api, "stable", db_path)
    api.orders[oid].update(status="canceled", filled_avg_price=101)
    ex.reconcile_open_orders(api, "stable", db_path)
    row, = ex.unverified_orders("stable", db_path)
    return api, oid, row["id"]


def _dispute(db_path, order_id, include_resolved=True):
    found = portfolio.fill_disputes(order_row_id=order_id, include_resolved=include_resolved, db_path=db_path)
    assert len(found) == 1, found
    return found[0]


def _restart(api):
    """A new process: module memory is gone, the broker (and the database) are not."""
    ex._REVISIONS_NOTED.clear()
    ex._RECONCILE_START.clear()
    fresh = FakeAlpaca(prices=dict(api.prices))
    fresh.orders = {k: dict(v) for k, v in api.orders.items()}
    fresh.positions = {k: dict(v) for k, v in api.positions.items()}
    return fresh


def _cash(db_path, strategy="stable"):
    return portfolio.get_strategy_state(strategy, db_path)["cash_budget"]


# ---------------------------------------------------------------------------
# The dispute and its evidence persist
# ---------------------------------------------------------------------------

def test_dispute_keeps_its_original_evidence_through_failures_status_changes_and_restarts(db_path):
    api, oid, row_id = _price_dispute(db_path)
    opened = _dispute(db_path, row_id)
    assert (opened["state"], opened["broker_status"], opened["broker_qty"], opened["broker_avg"]) == \
        ("open", "canceled", 2.0, 101.0)
    assert (opened["booked_qty"], opened["booked_avg"]) == (2.0, 100.0)
    api.fail_get_order = TimeoutError("read timed out")
    ex.reconcile_open_orders(api, "stable", db_path)
    ex.reconcile_open_orders(api, "stable", db_path)              # a repeat is counted, not duplicated
    api.fail_get_order = None
    api = _restart(api)
    api.orders[oid].update(filled_avg_price=None)                 # no price: the cost cannot be confirmed
    ex.reconcile_open_orders(api, "stable", db_path)
    api = _restart(api)
    api.forget_order(oid)                                         # the broker no longer knows the order
    ex.reconcile_open_orders(api, "stable", db_path)
    d = _dispute(db_path, row_id)
    assert d["state"] == "open"
    assert (d["broker_status"], d["broker_qty"], d["broker_avg"], d["reason"]) == \
        (opened["broker_status"], opened["broker_qty"], opened["broker_avg"], opened["reason"])
    sources = [(e["source"], e["times_seen"]) for e in d["evidence"]]
    assert sources == [("broker_report", 1), ("lookup_failed", 2), ("broker_report", 1), ("not_found", 1)]
    assert portfolio.order_state(row_id, db_path) == ("inconsistent_fill", 2.0, 100.0)
    assert portfolio.available_budget("stable", db_path) == pytest.approx(500)


def test_nothing_but_a_dispute_function_moves_a_disputed_row(db_path):
    _api, _oid, row_id = _price_dispute(db_path)
    for status in ("unresolved", "canceled", "unknown_at_broker", "awaiting_fill_price", "new"):
        assert portfolio.update_order(row_id, status, db_path=db_path) is False
    with pytest.raises(ValueError, match="mark_disputed"):
        portfolio.update_order(row_id, "inconsistent_fill", db_path=db_path)
    assert portfolio.order_state(row_id, db_path)[0] == "inconsistent_fill"


_PROCESS = r"""
import json, os, sys
sys.path.insert(0, os.getcwd())
from core import execution as ex
from tests.fakes import FakeAlpaca
db, state_file, mode = sys.argv[1], sys.argv[2], sys.argv[3]
api = FakeAlpaca(prices={"SPY": 100})
with open(state_file) as f:
    state = json.load(f)
api.orders = {} if mode == "not_found" else state["orders"]
api.positions = state["positions"]
if mode == "consistent":
    for o in api.orders.values():
        o.update(status="canceled", filled_qty=2.0, filled_avg_price=100.0)
ex.reconcile_open_orders(api, "stable", db)
print(json.dumps([o["status"] for o in ex.unverified_orders("stable", db)]))
"""


def test_dispute_survives_real_process_restarts_and_resolves_once(db_path, tmp_path):
    api, _oid, row_id = _price_dispute(db_path)
    state = tmp_path / "broker.json"
    state.write_text(json.dumps({"orders": api.orders, "positions": api.positions}))
    env = dict(os.environ, SINGHQUANT_DB_PATH=db_path)

    def run(mode):
        r = subprocess.run([sys.executable, "-c", _PROCESS, db_path, str(state), mode], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-1500:]
        return json.loads(r.stdout.strip().splitlines()[-1])

    assert run("not_found") == ["inconsistent_fill"]             # restart 1: the broker has no record
    assert run("same") == ["inconsistent_fill"]                  # restart 2: the same revised report
    assert run("consistent") == []                               # restart 3: the broker agrees with the ledger
    assert run("consistent") == []                               # restart 4: nothing left to do
    d = _dispute(db_path, row_id)
    assert d["state"] == "resolved_auto" and d["final_status"] == "canceled"
    assert [e["source"] for e in d["evidence"]] == ["broker_report", "not_found", "broker_report", "broker_report"]
    assert portfolio.order_state(row_id, db_path) == ("canceled", 2.0, 100.0)
    assert _cash(db_path) == pytest.approx(800)
    resolved = [t for t in get_trades_full("stable", db_path) if t["status"] == "dispute_resolved"]
    assert len(resolved) == 1


# ---------------------------------------------------------------------------
# Automatic recovery
# ---------------------------------------------------------------------------

def test_consistent_evidence_resolves_once_and_releases_only_the_unfilled_reservation(db_path):
    api, oid, row_id = _price_dispute(db_path)
    assert portfolio.available_budget("stable", db_path) == pytest.approx(500)
    api.orders[oid].update(filled_avg_price=100)
    for _ in range(3):
        ex.reconcile_open_orders(api, "stable", db_path)
    assert _dispute(db_path, row_id)["state"] == "resolved_auto"
    assert portfolio.available_budget("stable", db_path) == pytest.approx(800)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(2)
    events = [t for t in get_trades_full("stable", db_path) if t["status"] in ("dispute_resolved", "inconsistent_fill")]
    assert [t["status"] for t in events] == ["inconsistent_fill", "dispute_resolved"]


def test_a_dispute_over_an_unreadable_quantity_resolves_by_booking_the_consistent_report_once(db_path):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    res = ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", wait=False, db_path=db_path)
    real = api.get_order
    api.get_order = lambda oid: SimpleNamespace(id=oid, status="filled", filled_qty=None, filled_avg_price="100")
    ex.reconcile_open_orders(api, "stable", db_path)
    row, = ex.unverified_orders("stable", db_path)
    api.get_order = real
    api.fill_pending(res.order_id)
    for _ in range(2):
        ex.reconcile_open_orders(api, "stable", db_path)
    d = _dispute(db_path, row["id"])
    assert d["state"] == "resolved_auto" and d["resolution"] == "booked from a consistent broker report"
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(5)
    assert _cash(db_path) == pytest.approx(500)


def test_a_zero_fill_dispute_resolves_on_an_unfilled_final_report(db_path):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    res = ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", wait=False, db_path=db_path)
    real = api.get_order
    api.get_order = lambda oid: SimpleNamespace(id=oid, status="filled", filled_qty="0", filled_avg_price=None)
    ex.reconcile_open_orders(api, "stable", db_path)
    assert [o["status"] for o in ex.unverified_orders("stable", db_path)] == ["inconsistent_fill"]
    api.get_order = real
    api.cancel_pending(res.order_id)
    ex.reconcile_open_orders(api, "stable", db_path)
    assert ex.unverified_orders("stable", db_path) == []
    assert portfolio.available_budget("stable", db_path) == pytest.approx(1000)


# ---------------------------------------------------------------------------
# Manual resolution: audited, explicit, never a write-off
# ---------------------------------------------------------------------------

def _resolve(row_id, status, qty, avg, db_path, **kw):
    return portfolio.resolve_fill_dispute(row_id, status, qty, avg, operator="owner", note="checked fills page",
                                          db_path=db_path, **kw)


def test_price_correction_of_a_held_buy_moves_cash_and_cost_basis_by_the_exact_difference(db_path):
    _api, _oid, row_id = _price_dispute(db_path)
    plan = _resolve(row_id, "canceled", 2, 101, db_path)
    assert plan["cash_adjustment"] == pytest.approx(-2.0) and plan["qty_adjustment"] == 0
    assert _cash(db_path) == pytest.approx(798)
    assert portfolio.get_position("stable", "SPY", db_path)[:2] == pytest.approx((2, 101))
    assert portfolio.order_state(row_id, db_path) == ("canceled", 2.0, 101.0)
    d = _dispute(db_path, row_id)
    assert (d["state"], d["resolved_by"], d["resolution_note"]) == ("resolved_manual", "owner", "checked fills page")
    assert (d["broker_avg"], d["booked_avg"]) == (101.0, 100.0)            # the original evidence is kept
    assert d["evidence"][-1]["source"] == "operator"
    with sqlite3.connect(db_path) as conn:
        ev = conn.execute("SELECT event_type, qty_delta, cash_delta FROM ledger_events "
                          "WHERE event_type = 'DISPUTE_RESOLUTION'").fetchall()
    assert ev == [("DISPUTE_RESOLUTION", 0.0, pytest.approx(-2.0))]
    assert ex.unverified_orders("stable", db_path) == []
    with pytest.raises(ValueError, match="not disputed"):
        _resolve(row_id, "canceled", 2, 101, db_path)                       # never twice


def test_an_unbooked_fill_is_booked_by_the_resolution(db_path):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", wait=False, db_path=db_path)
    api.get_order = lambda oid: SimpleNamespace(id=oid, status="filled", filled_qty=None, filled_avg_price="100")
    ex.reconcile_open_orders(api, "stable", db_path)
    row, = ex.unverified_orders("stable", db_path)
    plan = _resolve(row["id"], "filled", 5, 100, db_path)
    assert plan["qty_adjustment"] == pytest.approx(5) and plan["cash_adjustment"] == pytest.approx(-500)
    assert portfolio.get_position("stable", "SPY", db_path)[:2] == pytest.approx((5, 100))
    assert _cash(db_path) == pytest.approx(500)
    assert portfolio.available_budget("stable", db_path) == pytest.approx(500)


def test_sell_proceeds_correction_is_realized_and_never_touches_the_remaining_cost(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", db_path=db_path, **FAST)
    api.fill_mode = "pending"
    api.set_price("SPY", 110)
    sell = ex.submit_and_track(api, "stable", "SPY", "sell", 5, 110, "exit", wait=False, db_path=db_path)
    api.fill_pending(sell.order_id, fraction=0.4)
    ex.reconcile_open_orders(api, "stable", db_path)
    cash_before = _cash(db_path)
    api.orders[sell.order_id].update(status="canceled", filled_avg_price=111)
    ex.reconcile_open_orders(api, "stable", db_path)
    row, = ex.unverified_orders("stable", db_path)
    plan = _resolve(row["id"], "canceled", 2, 111, db_path)
    assert plan["cash_adjustment"] == pytest.approx(2.0) and plan["realized_adjustment"] == pytest.approx(2.0)
    assert _cash(db_path) == pytest.approx(cash_before + 2)
    assert portfolio.get_position("stable", "SPY", db_path)[:2] == pytest.approx((3, 100))


@pytest.mark.parametrize("args,match", [
    (("canceled", 1, 101), "never un-books"),
    (("new", 2, 101), "FINAL status"),
    (("partially_filled", 2, 101), "FINAL status"),
    (("filled", 2, 101), "filled all"),
    (("canceled", 2, None), "average fill price"),
    (("canceled", 2, float("nan")), "average fill price"),
    (("canceled", 9, 101), "exceeds"),
    (("canceled", 2, 100.5), "differ from the broker's last recorded report"),
], ids=["fewer-than-booked", "working", "partial-working", "filled-but-partial", "no-price", "nan-price",
        "overfill", "differs-from-evidence"])
def test_refused_resolutions_change_nothing(db_path, args, match):
    _api, _oid, row_id = _price_dispute(db_path)
    cash, pos = _cash(db_path), portfolio.get_position("stable", "SPY", db_path)
    with pytest.raises(ValueError, match=match):
        _resolve(row_id, *args, db_path)
    assert _cash(db_path) == cash and portfolio.get_position("stable", "SPY", db_path) == pos
    assert portfolio.order_state(row_id, db_path)[0] == "inconsistent_fill"
    assert _dispute(db_path, row_id)["state"] == "open"


def test_a_resolution_needs_an_operator_and_a_note(db_path):
    _api, _oid, row_id = _price_dispute(db_path)
    for operator, note in (("", "x"), ("owner", ""), ("  ", "  ")):
        with pytest.raises(ValueError, match="operator name and a note"):
            portfolio.resolve_fill_dispute(row_id, "canceled", 2, 101, operator=operator, note=note, db_path=db_path)


def test_figures_that_differ_from_the_recorded_report_need_an_explicit_flag_and_are_recorded(db_path):
    _api, _oid, row_id = _price_dispute(db_path)
    plan = _resolve(row_id, "canceled", 2, 100.5, db_path, allow_evidence_mismatch=True)
    assert plan["evidence_mismatch"] is True
    with sqlite3.connect(db_path) as conn:
        extra, = conn.execute("SELECT extra FROM ledger_events WHERE event_type = 'DISPUTE_RESOLUTION'").fetchone()
    assert "evidence_mismatch=True" in extra


def test_a_failure_inside_the_resolution_rolls_everything_back(db_path, monkeypatch):
    """A crash mid-resolution (e.g. the process is killed): nothing is half-applied."""
    _api, _oid, row_id = _price_dispute(db_path)
    cash, pos = _cash(db_path), portfolio.get_position("stable", "SPY", db_path)

    def crash(*a, **kw):
        raise RuntimeError("process killed")

    monkeypatch.setattr(portfolio, "_insert_event", crash)
    with pytest.raises(RuntimeError):
        _resolve(row_id, "canceled", 2, 101, db_path)
    assert _cash(db_path) == cash and portfolio.get_position("stable", "SPY", db_path) == pos
    assert portfolio.order_state(row_id, db_path) == ("inconsistent_fill", 2.0, 100.0)
    d = _dispute(db_path, row_id)
    assert d["state"] == "open" and [e["source"] for e in d["evidence"]] == ["broker_report"]


def test_an_automatic_resolution_that_lands_first_makes_the_manual_one_refuse(db_path):
    api, oid, row_id = _price_dispute(db_path)
    assert portfolio.plan_fill_dispute_resolution(row_id, "canceled", 2, 101, db_path=db_path)
    api.orders[oid].update(filled_avg_price=100)
    ex.reconcile_open_orders(api, "stable", db_path)                       # the engine settles it meanwhile
    with pytest.raises(ValueError, match="not disputed"):
        _resolve(row_id, "canceled", 2, 101, db_path)
    assert _cash(db_path) == pytest.approx(800)                            # booked once, never corrected twice


def test_the_tool_dry_runs_by_default_and_journals_a_confirmed_resolution(db_path, capsys):
    _api, _oid, row_id = _price_dispute(db_path)
    base = ["resolve", str(row_id), "--broker-status", "canceled", "--broker-filled-qty", "2",
            "--broker-avg-price", "101", "--operator", "owner", "--note", "fills page, order page"]
    assert reconcile_order.main(base, db_path=db_path) == 0
    assert "DRY RUN" in capsys.readouterr().out
    assert portfolio.order_state(row_id, db_path)[0] == "inconsistent_fill"
    assert reconcile_order.main(base + ["--confirm"], db_path=db_path) == 0
    assert "Resolved dispute" in capsys.readouterr().out
    journal = [t for t in get_trades_full("stable", db_path) if t["status"] == "dispute_resolved_manual"]
    assert len(journal) == 1 and "resolved by owner" in journal[0]["reason"]
    assert reconcile_order.main(base + ["--confirm"], db_path=db_path) == 1
    assert "REFUSED" in capsys.readouterr().out
    assert reconcile_order.main(["disputes", "--all"], db_path=db_path) == 0
    out = capsys.readouterr().out
    assert "resolved_manual" in out and "broker_report" in out and "operator" in out


def test_the_open_order_list_points_to_the_dispute(db_path, capsys):
    _api, _oid, row_id = _price_dispute(db_path)
    reconcile_order.main([], db_path=db_path)
    assert "FILL DISPUTE #1" in capsys.readouterr().out
    rc = reconcile_order.main(["release", str(row_id), "--broker-filled-qty", "2", "--note", "x", "--confirm"],
                              db_path=db_path)
    assert rc == 1 and "open fill dispute" in capsys.readouterr().out


@pytest.mark.parametrize("broker_answer", ["still_contradicts", "not_found", "opens_in_this_pass"])
def test_an_old_dispute_is_alerted_with_the_dispute_procedure_not_a_release(db_path, broker_answer):
    if broker_answer == "opens_in_this_pass":
        # Pending for two hours, then the broker reports 50 filled of the 5 requested.
        api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
        oid = ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", wait=False, db_path=db_path).order_id
        row_id, = [o["id"] for o in portfolio.open_orders("stable", db_path=db_path)]
        api.orders[oid].update(status="filled", filled_qty=50.0, filled_avg_price=100.0)
    else:
        api, oid, row_id = _price_dispute(db_path)
    if broker_answer == "not_found":
        api.forget_order(oid)
    with sqlite3.connect(db_path) as conn:   # the dispute is two hours old
        conn.execute("UPDATE orders SET submitted_at = datetime('now', '-2 hours') WHERE id = ?", (row_id,))
    alerts = []
    ctx = make_ctx("stable", api, {"SPY": None}, db_path=db_path, alert=lambda **kw: alerts.append(kw))
    run_cycle(ctx, api, **FAST)
    mine = [a for a in alerts if str(row_id) in a["message"]]
    assert [a["alert_type"] for a in mine] == ["FILL DISPUTE UNRESOLVED"], alerts
    assert "Resolving a disputed fill" in mine[0]["message"] and "release it" not in mine[0]["message"]
    assert _dispute(db_path, row_id)["state"] == "open"
    assert portfolio.order_state(row_id, db_path)[0] == "inconsistent_fill"


# ---------------------------------------------------------------------------
# Protective exits and duplicate submissions while a dispute is open
# ---------------------------------------------------------------------------

def test_a_protective_exit_sells_the_booked_shares_of_a_settled_disputed_buy(db_path):
    api, _oid, row_id = _price_dispute(db_path)
    api.fill_mode = "fill"
    api.set_price("SPY", 80)
    ctx = make_ctx("stable", api, {"SPY": None}, db_path=db_path)
    result = run_cycle(ctx, api, **FAST)
    assert result["tickers"]["SPY"] == "emergency-exit"
    assert [o["side"] for o in api.submitted] == ["buy", "sell"]
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 0
    assert _dispute(db_path, row_id)["state"] == "open"                     # the exit does not settle the cost
    buy = ex.submit_and_track(api, "stable", "QQQ", "buy", 1, 100, "entry", db_path=db_path, **FAST)
    assert buy.status == "refused" and "unknown broker outcome" in buy.message
    # Resolved later, with nothing held any more: the correction is realized.
    plan = _resolve(row_id, "canceled", 2, 101, db_path)
    assert plan["realized_adjustment"] == pytest.approx(-2.0)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == 0


def test_a_disputed_buy_that_may_still_fill_blocks_sells_of_its_symbol(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 2, 100, "first", db_path=db_path, **FAST)
    api.fill_mode = "pending"
    ex.submit_and_track(api, "stable", "SPY", "buy", 3, 100, "second", wait=False, db_path=db_path)
    api.get_order = lambda oid: SimpleNamespace(id=oid, status="partially_filled", filled_qty="", filled_avg_price=None)
    ex.reconcile_open_orders(api, "stable", db_path)
    assert [o["status"] for o in ex.unverified_orders("stable", db_path)] == ["inconsistent_fill"]
    before = len(api.submitted)
    res = ex.submit_and_track(api, "stable", "SPY", "sell", 2, 100, "stop", db_path=db_path, **FAST)
    assert res.status == "refused" and len(api.submitted) == before


def test_a_disputed_sell_blocks_a_second_sell_of_the_same_shares(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100, "entry", db_path=db_path, **FAST)
    api.fill_mode = "pending"
    sell = ex.submit_and_track(api, "stable", "SPY", "sell", 5, 100, "exit", wait=False, db_path=db_path)
    api.fill_pending(sell.order_id, fraction=0.4)
    ex.reconcile_open_orders(api, "stable", db_path)
    api.orders[sell.order_id].update(status="canceled", filled_avg_price=99)
    ex.reconcile_open_orders(api, "stable", db_path)
    assert [o["side"] for o in ex.unverified_orders("stable", db_path)] == ["sell"]
    before = len(api.submitted)
    res = ex.submit_and_track(api, "stable", "SPY", "sell", 3, 100, "stop", db_path=db_path, **FAST)
    assert res.status == "refused" and len(api.submitted) == before
    with pytest.raises(portfolio.OrderConflict):
        portfolio.reserve_sell_order("stable", "SPY", 3, 100, db_path=db_path)


def test_selling_more_than_the_ledger_holds_is_refused_at_resolution(db_path):
    api = FakeAlpaca(prices={"SPY": 100})
    ex.submit_and_track(api, "stable", "SPY", "buy", 2, 100, "entry", db_path=db_path, **FAST)
    api.fill_mode = "pending"
    sell = ex.submit_and_track(api, "stable", "SPY", "sell", 2, 100, "exit", wait=False, db_path=db_path)
    api.get_order = lambda oid: SimpleNamespace(id=oid, status="filled", filled_qty="", filled_avg_price="100")
    ex.reconcile_open_orders(api, "stable", db_path)
    row, = ex.unverified_orders("stable", db_path)
    # The ledger now holds less than the broker says was sold (simulated directly).
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE positions SET qty = 1 WHERE strategy = 'stable' AND symbol = 'SPY'")
    with pytest.raises(ValueError, match="ledger holds only"):
        _resolve(row["id"], "filled", 2, 100, db_path)
    assert portfolio.order_state(row["id"], db_path)[0] == "inconsistent_fill"
    assert sell.order_id in api.orders


# ---------------------------------------------------------------------------
# Schema 1 -> 2
# ---------------------------------------------------------------------------

def test_a_schema_1_database_migrates_and_an_old_disputed_row_gets_its_record(tmp_path):
    path = str(tmp_path / "v1.db")
    init_db(path)
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE fill_dispute_evidence")
    conn.execute("DROP TABLE fill_disputes")
    conn.execute("PRAGMA user_version = 1")
    conn.execute("""INSERT INTO orders (strategy, symbol, side, requested_qty, signal_price, broker_order_id, status,
                                        filled_qty, filled_avg_price, reason, submitted_at, updated_at, client_order_id)
                    VALUES ('stable','SPY','buy',5,100,'ord-1','inconsistent_fill',0,NULL,'x',
                            '2026-12-18T15:00:00+00:00','2026-12-18T15:00:00+00:00','sq-old')""")
    conn.execute("INSERT INTO trades (timestamp, strategy, asset, action, price, quantity) "
                 "VALUES ('2026-12-18', 'stable', 'SPY', 'BUY', 1, 1)")
    conn.commit()
    conn.close()
    assert init_db(path) == SCHEMA_VERSION == 2
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM fill_disputes").fetchone()[0] == 0
    with pytest.raises(ValueError, match="open fill dispute"):
        portfolio.release_order_manually(1, 0, db_path=path)
    api = FakeAlpaca(prices={"SPY": 100})
    api.get_order = lambda oid: (_ for _ in ()).throw(FakeAPIError("order not found", 404))
    ex.reconcile_open_orders(api, "stable", path)
    d = _dispute(path, 1)
    assert d["state"] == "open" and "already marked inconsistent_fill" in d["reason"]
    assert [e["source"] for e in d["evidence"]] == ["not_found"]
