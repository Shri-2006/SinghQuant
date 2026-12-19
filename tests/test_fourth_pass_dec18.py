"""
Fourth pass: the December 18 fills as a sizing / budget fixture (assignment P1-5).

The fills below are the ones recorded on Dec 18 (quantity @ average fill price).
The persisted stable cash budget afterwards was 0.10768960000004313, risky1's
150.7392.

Findings this file pins down (no defect; documented in ENGINEERING_AUDIT.md):
  * MAX_POSITION_SIZE is a sizing TARGET evaluated at the signal price, not a
    cap on the filled notional. AAPL ($200.24), MSFT ($201.37) and DIA ($200.03)
    exceeded $200 only because the market order filled above the signal price.
  * The hard invariant holds: every reservation (qty x signal price) fits the
    available budget at the moment it is made, atomically.
  * The cash budget can go slightly negative after adverse slippage on market
    orders (not on Dec 18: 0.1077 left). That is bounded by slippage, alerted
    (R-3) and blocks further entries; it is not a sizing bug.
"""
import pytest

from core import portfolio
from core.config import CAPITAL, MAX_POSITION_SIZE
from strategies.common import run_cycle
from tests.conftest import make_featured_df
from tests.fakes import FakeAlpaca
from tests.test_engine import make_ctx, always, FAST

DEC18_STABLE = [("SPY", 0.2781, 715.844), ("QQQ", 0.2997, 664.592), ("AAPL", 0.6084, 329.118),
                ("MSFT", 0.4554, 442.186), ("DIA", 0.4080, 490.272)]
DEC18_RISKY1 = [("NVDA", 0.3629, 135.742)]
PERSISTED_STABLE_CASH = 0.10768960000004313
PERSISTED_RISKY1_CASH = 150.7392          # as recorded in the incident notes (rounded to 4 decimals)


def test_ledger_replay_reproduces_the_persisted_cash_exactly(db_path):
    for strategy, fills in (("stable", DEC18_STABLE), ("risky1", DEC18_RISKY1)):
        for sym, qty, px in fills:
            portfolio.apply_fill(strategy, sym, "buy", qty, px, db_path=db_path)
    assert portfolio.get_strategy_state("stable", db_path)["cash_budget"] == pytest.approx(PERSISTED_STABLE_CASH,
                                                                                         abs=1e-9)
    assert portfolio.get_strategy_state("risky1", db_path)["cash_budget"] == pytest.approx(PERSISTED_RISKY1_CASH,
                                                                                         abs=1e-4)
    notional = {sym: qty * px for sym, qty, px in DEC18_STABLE}
    over = sorted(s for s, n in notional.items() if n > MAX_POSITION_SIZE["stable"])
    assert over == ["AAPL", "DIA", "MSFT"]                                   # the three observed > $200
    assert max(notional.values()) - MAX_POSITION_SIZE["stable"] < 1.5        # by slippage only
    assert sum(notional.values()) <= CAPITAL["stable"]


def test_engine_reproduces_dec18_sizing_and_never_reserves_beyond_budget(db_path, monkeypatch):
    """
    Signal price = the price at which round(200 / price, 4) gives the Dec 18
    quantity (the previous daily close is not in the logs); the broker fills
    at the recorded Dec 18 price. The engine must size every order inside the
    budget available at that moment.
    """
    signal = {sym: MAX_POSITION_SIZE["stable"] / qty for sym, qty, _ in DEC18_STABLE}
    api = FakeAlpaca(cash=100_000, prices={sym: px for sym, _, px in DEC18_STABLE})
    frames = {sym: make_featured_df(price=signal[sym], atr=signal[sym] * 0.01) for sym, _, _ in DEC18_STABLE}
    ctx = make_ctx("stable", api, frames, decide=always("BUY"), db_path=db_path)

    reservations = []
    real_reserve = portfolio.reserve_buy_order

    def watch(strategy, symbol, qty, signal_price, **kw):
        available = portfolio.available_budget(strategy, kw.get("db_path"))
        row, avail_inside = real_reserve(strategy, symbol, qty, signal_price, **kw)
        reservations.append((symbol, qty, signal_price, available, row is not None))
        return row, avail_inside
    monkeypatch.setattr(portfolio, "reserve_buy_order", watch)

    summary = run_cycle(ctx, api, **FAST)
    assert all(v.startswith("buy") for v in summary["tickers"].values()), summary["tickers"]
    for sym, qty, _ in DEC18_STABLE:
        assert portfolio.get_position_qty("stable", sym, db_path) == pytest.approx(qty)
    for sym, qty, sig, available, accepted in reservations:
        assert accepted and qty * sig <= available + 1e-6           # the hard invariant
    cash = portfolio.get_strategy_state("stable", db_path)["cash_budget"]
    assert cash == pytest.approx(PERSISTED_STABLE_CASH, abs=1e-6)
    assert cash >= 0


def test_adverse_slippage_can_overdraw_by_at_most_the_slippage_and_blocks_entries(db_path):
    """Market orders: the budget check is at the signal price; a fill above it can overdraw slightly."""
    syms = ["SPY", "QQQ", "AAPL", "MSFT", "DIA"]
    api = FakeAlpaca(cash=100_000, prices={s: 100.0 for s in syms + ["IWM"]}, slippage=0.01)
    frames = {s: make_featured_df(price=100.0, atr=1.0) for s in syms}
    ctx = make_ctx("stable", api, frames, decide=always("BUY"), db_path=db_path)
    run_cycle(ctx, api, **FAST)
    cash = portfolio.get_strategy_state("stable", db_path)["cash_budget"]
    assert cash < 0                                                   # every fill 1% above the signal
    assert abs(cash) <= CAPITAL["stable"] * 0.01 + 1e-6               # bounded by the slippage
    frames["IWM"] = make_featured_df(price=100.0, atr=1.0)
    ctx2 = make_ctx("stable", api, frames, decide=always("BUY"), db_path=db_path)
    out = run_cycle(ctx2, api, **FAST)["tickers"]
    assert out["IWM"] in ("budget-exhausted", "below-min")
    assert portfolio.get_position_qty("stable", "IWM", db_path) == 0.0
