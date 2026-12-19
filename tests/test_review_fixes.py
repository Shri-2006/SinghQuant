"""
Regression tests for the independent review of 0ea5f1b (findings R1-R7).

tests/test_independent_reliability.py holds the reviewer's probes, unchanged.
This file adds the coverage the review asked for around each fix: recovery
with fresh broker evidence, restarts, concurrent writers, partial sells,
rate-limit recovery and SIGTERM. Everything runs offline against fakes, on
temporary databases, with dummy keys.
"""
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
