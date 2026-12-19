"""
Manual resolution of orders whose broker state the engine cannot establish
(fourth pass F-07).

The engine never releases an open order just because it is old. An order it
cannot refresh (lookups failing, never acknowledged, broker numbers that
contradict the ledger) keeps blocking its symbol AND every new entry, keeps
its budget reservation, and is alerted after UNRESOLVED_ORDER_ALERT_SECONDS.
Only a human releases it, after checking the broker (Alpaca dashboard ->
Orders, search by the client order id shown below):

    python tools/reconcile_order.py
        list every open order, with its age and why it is open

    python tools/reconcile_order.py release ORDER_ID --broker-filled-qty QTY --note "why" --confirm
        the broker shows the order is finished (canceled, expired, rejected,
        or never received) and QTY is what it shows as FILLED. Refused
        unless QTY equals what is already booked locally, so a fill can never
        be dropped by a release. Journaled as a RECONCILE row in trades.

If the broker shows MORE filled than is booked, do not release: the engine
books it as soon as the broker answers a lookup (or, if the order is truly
lost to the engine, resolve the position afterwards with
tools/reconcile_position.py and the broker's account activities).

Without --confirm nothing is changed (dry run). Run it against the live
database only while the containers are stopped or after `tools/safe_mode.py`,
so the engine is not mid-reconciliation.
"""
import argparse
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core import portfolio  # noqa: E402
from core.logger import db_connection, log_trade  # noqa: E402

STRATEGIES = ["stable", "risky1", "risky2"]


def _age(iso):
    try:
        ts = datetime.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return "?"
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    secs = max(0, int((datetime.now(timezone.utc) - ts).total_seconds()))
    return f"{secs // 3600}h{(secs % 3600) // 60:02d}m"


def _print_open(db_path=None):
    rows = []
    for s in STRATEGIES:
        rows += [(s, o) for o in portfolio.open_orders(s, db_path=db_path)]
    if not rows:
        print("No open orders.")
        return rows
    for s, o in rows:
        reserved = ""
        if o["side"] == "buy" and o.get("signal_price"):
            reserved = f"  reserves ${(o['requested_qty'] - (o['filled_qty'] or 0)) * o['signal_price']:.2f}"
        print(f"#{o['id']:<5d} {s:7s} {o['side']:4s} {o['requested_qty']:.6f} {o['symbol']:10s} "
              f"status {o['status']:20s} filled {o['filled_qty'] or 0:.6f}  age {_age(o['submitted_at'])}{reserved}\n"
              f"        broker id {o['broker_order_id'] or '-'}  client id {o['client_order_id'] or '-'}")
    return rows


def main(argv=None, db_path=None):
    p = argparse.ArgumentParser(description="Release orders the trading engine cannot reconcile.")
    sub = p.add_subparsers(dest="cmd")
    sp = sub.add_parser("release")
    sp.add_argument("order_id", type=int)
    sp.add_argument("--broker-filled-qty", type=float, required=True,
                    help="quantity the BROKER shows as filled for this order")
    sp.add_argument("--note", required=True, help="who checked what at the broker, and why")
    sp.add_argument("--confirm", action="store_true", help="actually change the database (default: dry run)")
    a = p.parse_args(argv)

    if a.cmd is None:
        _print_open(db_path)
        return 0

    with db_connection(db_path, readonly=True) as conn:
        row = conn.execute("SELECT strategy, symbol, side, requested_qty, status, filled_qty FROM orders WHERE id = ?",
                           (a.order_id,)).fetchone()
    if row is None:
        print(f"No order #{a.order_id}.")
        return 1
    strategy, symbol, side, requested, status, filled = row
    print(f"#{a.order_id} {strategy} {side} {requested} {symbol}: status {status}, booked filled {filled}")
    if not a.confirm:
        print("DRY RUN: add --confirm to release it.")
        return 0
    try:
        order = portfolio.release_order_manually(a.order_id, a.broker_filled_qty, db_path=db_path)
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 1
    log_trade(order["strategy"], order["symbol"], "RECONCILE", 0.0, order["requested_qty"], pnl=None,
              order_id=order["broker_order_id"], status="released_manual",
              filled_qty=order["filled_qty"], reason=f"order released manually: {a.note}", db_path=db_path)
    print(f"Released #{a.order_id}; it no longer blocks {order['symbol']} or new entries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
