"""Additional P-8 checks for b931d81. Offline only. Copy into tests/ and run
python -m pytest tests/test_p8_followup.py -q
"""
from types import SimpleNamespace

import pytest

from core import execution as ex, portfolio
from tests.fakes import FakeAlpaca
from tests.test_engine import FAST
from tests.test_p8_fill_disputes import _price_dispute, _dispute, _resolve


@pytest.mark.parametrize("status", ["partially_filled", "unknown", "filled", "rejected"])
def test_inconclusive_status_does_not_clear_a_price_dispute(db_path, status):
    api, oid, row = _price_dispute(db_path)
    # The prior final report said canceled with 2/5 filled at 101, while
    # 2/5 at 100 were booked. No extra shares have been reported.
    # A stale nonfinal snapshot or a contradictory final one does not settle it.
    api.orders[oid].update(status=status, filled_qty=2, filled_avg_price=100)
    report = {}
    ex.reconcile_open_orders(api, "stable", db_path, report=report)
    result = (_dispute(db_path, row)["state"], portfolio.order_state(row, db_path)[0],
              row in report["unverified"])
    assert result == ("open", "inconsistent_fill", True)


@pytest.mark.parametrize("status", ["filled", "rejected"])
@pytest.mark.parametrize("phase", ["submit", "reconcile"])
def test_contradictory_status_and_quantity_never_book(db_path, status, phase):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    original = api.submit_order

    def report(oid):
        # A five-share quantity order, with two shares purportedly filled.
        return SimpleNamespace(id=oid, status=status, filled_qty="2", filled_avg_price="100")

    if phase == "submit":
        api.submit_order = lambda **kwargs: report(original(**kwargs).id)
    order = ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100,
                                "injected inconsistent reply", wait=False, db_path=db_path)
    if phase == "reconcile":
        api.get_order = report
        ex.reconcile_open_orders(api, "stable", db_path)
    observed = (portfolio.get_position_qty("stable", "SPY", db_path),
                portfolio.get_strategy_state("stable", db_path)["cash_budget"],
                [r["status"] for r in ex.unverified_orders("stable", db_path)])
    assert observed == (0, 1000, ["inconsistent_fill"])


def test_price_correction_after_selling_one_of_two_shares(db_path):
    api, _, row = _price_dispute(db_path)
    api.fill_mode = "fill"
    api.set_price("SPY", 80)
    sold = ex.submit_and_track(api, "stable", "SPY", "sell", 1, 80, "partial exit",
                               db_path=db_path, **FAST)
    assert sold.filled_qty == pytest.approx(1)
    plan = _resolve(row, "canceled", 2, 101, db_path)
    qty, avg, _ = portfolio.get_position("stable", "SPY", db_path)
    # Both shares cost 101, so one dollar of the correction is realized,
    # the other increases the remaining share's entry price by one dollar.
    assert (qty, avg, plan["realized_adjustment"], plan["cash_adjustment"]) == pytest.approx((1, 101, -1, -2))


def test_control_agreeing_canceled_report_is_sufficient(db_path):
    api, oid, row = _price_dispute(db_path)
    api.orders[oid].update(status="canceled", filled_qty=2, filled_avg_price=100)
    ex.reconcile_open_orders(api, "stable", db_path)
    assert _dispute(db_path, row)["state"] == "resolved_auto"
    assert portfolio.order_state(row, db_path) == ("canceled", 2, 100)
