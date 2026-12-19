"""Proposed P-8 and P-9 acceptance tests for SinghQuant at 4284799.

Copy this module into tests/ in a disposable checkout and run
python -m pytest tests/test_owner_policies.py -q -s
Uses tests/conftest.py, a fake broker and a temporary DB. No Docker needed.
"""
from pathlib import Path

import pytest
import yaml

from core import execution as ex, portfolio
from tests.fakes import FakeAlpaca
from tools import reconcile_order


def _disputed_price(db_path):
    api = FakeAlpaca(prices={"SPY": 100}, fill_mode="pending")
    res = ex.submit_and_track(api, "stable", "SPY", "buy", 5, 100,
                              "P-8 synthetic test", wait=False, db_path=db_path)
    oid = res.order_id
    api.fill_pending(oid, fraction=0.4)
    ex.reconcile_open_orders(api, "stable", db_path)
    # The final broker report revises cost to $202. Only $200 has been booked.
    api.orders[oid].update(status="canceled", filled_avg_price=101)
    ex.reconcile_open_orders(api, "stable", db_path)
    row, = ex.unverified_orders("stable", db_path)
    assert row["status"] == "inconsistent_fill"
    assert portfolio.order_state(row["id"], db_path)[1:] == (2, 100)
    assert portfolio.get_strategy_state("stable", db_path)["cash_budget"] == pytest.approx(800)
    return api, oid, row["id"]


def _still_blocking(db_path, row_id):
    assert any(o["id"] == row_id for o in ex.unverified_orders("stable", db_path)), (
        portfolio.order_state(row_id, db_path),
        portfolio.available_budget("stable", db_path),
    )
    assert portfolio.available_budget("stable", db_path) == pytest.approx(500)


def test_p8_matching_quantity_alone_cannot_clear_price_dispute(db_path):
    _, _, row_id = _disputed_price(db_path)
    rc = reconcile_order.main(["release", str(row_id), "--broker-filled-qty", "2",
                               "--note", "Only quantity was checked", "--confirm"], db_path=db_path)
    _still_blocking(db_path, row_id)
    assert rc != 0


@pytest.mark.parametrize("next_report", ["not_found", "no_price", "timeout_then_not_found"])
def test_p8_inconclusive_followup_preserves_dispute(db_path, next_report):
    api, oid, row_id = _disputed_price(db_path)
    if next_report == "timeout_then_not_found":
        api.fail_get_order = TimeoutError("temporary outage")
        ex.reconcile_open_orders(api, "stable", db_path)
        api.fail_get_order = None
        _still_blocking(db_path, row_id)
    if next_report == "no_price":
        api.orders[oid].update(filled_avg_price=None)
    else:
        api.forget_order(oid)
    ex.reconcile_open_orders(api, "stable", db_path)
    _still_blocking(db_path, row_id)


def test_p8_control_consistent_final_report_clears_dispute_once(db_path):
    api, oid, row_id = _disputed_price(db_path)
    api.orders[oid].update(status="canceled", filled_qty=2, filled_avg_price=100)
    for _ in range(2):
        ex.reconcile_open_orders(api, "stable", db_path)
    assert portfolio.order_state(row_id, db_path) == ("canceled", 2, 100)
    assert not ex.unverified_orders("stable", db_path)
    assert portfolio.available_budget("stable", db_path) == pytest.approx(800)
    assert portfolio.get_position_qty("stable", "SPY", db_path) == pytest.approx(2)


def test_p9_only_publish_dashboard_on_loopback():
    path = Path(__file__).resolve().parents[1] / "docker-compose.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["services"]["dashboard"]["ports"] == ["127.0.0.1:8501:8501"]
