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

DISPUTED FILLS (status inconsistent_fill, owner policy P-8). The broker's
report contradicted what is booked (quantity, price or cost). A release is
always refused for them. The engine ends a dispute by itself as soon as the
broker reports figures that agree with the ledger. Otherwise:

    python tools/reconcile_order.py disputes [--all] [--order ORDER_ID]
        every open (or, with --all, also resolved) dispute with all of its
        evidence: the report that opened it, later reports, not-found answers,
        failed lookups and operator actions, each with when and how often

    python tools/reconcile_order.py resolve ORDER_ID --broker-status STATUS \
        --broker-filled-qty QTY --broker-avg-price PRICE \
        --operator NAME --note "what you checked" [--evidence-differs] --confirm
        STATUS is the order's FINAL status at the broker (filled, canceled,
        expired or rejected); QTY and PRICE are its total filled quantity and
        average fill price from the broker's own fill record (Alpaca dashboard
        -> Orders, and Account -> Activities -> fills). The dry run (no
        --confirm) prints exactly what will change: unbooked shares are
        booked, the cost or proceeds of booked shares corrected, cash moved by
        the exact difference. Nothing is ever written off. Refused when the
        figures differ from the broker's last recorded report, unless
        --evidence-differs (say why in --note); refused for fewer shares than
        are booked and for a sell beyond the ledger. A buy's cost correction
        is split between the shares still held and P&L already realized (some
        of the order's shares may have been sold since), derived from the
        ledger's average-cost history; if that history cannot support the
        split (a write-off, a gap, unbooked shares filled around a sale) the
        resolution is refused and the dispute stays open. The dispute keeps
        its original evidence and records who resolved it, when and why;
        journaled as a DISPUTE_RESOLUTION ledger event and a RECONCILE row in
        the same transaction. With --confirm the plan is recomputed inside that
        transaction and the command refuses if it differs from the plan it
        printed (another writer changed the ledger in between).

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
    disputes = {d["order_id"]: d for d in portfolio.fill_disputes(db_path=db_path)}
    for s, o in rows:
        reserved = ""
        if o["side"] == "buy" and o.get("signal_price"):
            reserved = f"  reserves ${(o['requested_qty'] - (o['filled_qty'] or 0)) * o['signal_price']:.2f}"
        print(f"#{o['id']:<5d} {s:7s} {o['side']:4s} {o['requested_qty']:.6f} {o['symbol']:10s} "
              f"status {o['status']:20s} filled {o['filled_qty'] or 0:.6f}  age {_age(o['submitted_at'])}{reserved}\n"
              f"        broker id {o['broker_order_id'] or '-'}  client id {o['client_order_id'] or '-'}")
        d = disputes.get(o["id"])
        if d is not None:
            print(f"        FILL DISPUTE #{d['id']}: {d['reason']} (opened {d['opened_at']}); release refused, "
                  f"see `disputes --order {o['id']}` and `resolve`")
    return rows


def _fmt(v):
    return "-" if v is None else f"{v:g}" if isinstance(v, float) else str(v)


def _print_disputes(db_path=None, include_resolved=False, order_id=None):
    found = portfolio.fill_disputes(order_row_id=order_id, include_resolved=include_resolved, db_path=db_path)
    if not found:
        print("No fill disputes." if include_resolved else "No open fill disputes.")
        return found
    for d in found:
        print(f"Dispute #{d['id']} {d['state']}: order #{d['order_id']} {d['strategy']} {d['side']} "
              f"{_fmt(d['requested_qty'])} {d['symbol']}")
        print(f"    opened {d['opened_at']}: {d['reason']}")
        print(f"    booked at opening  {_fmt(d['booked_qty'])} @ {_fmt(d['booked_avg'])}")
        print(f"    broker at opening  {_fmt(d['broker_status'])} {_fmt(d['broker_qty'])} @ {_fmt(d['broker_avg'])}")
        for e in d["evidence"]:
            seen = f" (seen {e['times_seen']}x, last {e['last_seen_at']})" if e["times_seen"] > 1 else ""
            print(f"      {e['observed_at']} {e['source']:13s} {_fmt(e['broker_status'])} {_fmt(e['broker_qty'])} @ "
                  f"{_fmt(e['broker_avg'])}{seen}  {e['detail'] or ''}")
        if d["state"] != "open":
            print(f"    {d['state']} {d['resolved_at']} by {d['resolved_by'] or 'the engine'}: {d['resolution']}; "
                  f"final {d['final_status']} {_fmt(d['final_qty'])} @ {_fmt(d['final_avg'])}; qty "
                  f"{_fmt(d['qty_adjustment'])}, cash {_fmt(d['cash_adjustment'])}, realized "
                  f"{_fmt(d['realized_adjustment'])}  {d['resolution_note'] or ''}")
    return found


def _print_plan(plan):
    held, avg = plan["position_before"]
    new_qty, new_avg = plan["position_after"]
    print(f"Order #{plan['order_id']} {plan['strategy']} {plan['side']} {plan['requested_qty']:g} {plan['symbol']}, "
          f"dispute #{plan['dispute_id'] if plan['dispute_id'] is not None else '(none recorded)'}: "
          f"{plan['dispute_reason'] or ''}")
    print(f"  booked now      {plan['booked_qty']:g} @ {_fmt(plan['booked_avg'])}")
    print(f"  broker (yours)  {plan['final_status']} {plan['final_qty']:g} @ {_fmt(plan['final_avg'])}")
    if plan["recorded_evidence"]:
        r = plan["recorded_evidence"]
        print(f"  last recorded   {r['broker_status']} {_fmt(r['broker_qty'])} @ {_fmt(r['broker_avg'])} "
              f"({r['observed_at']}){'  <- DIFFERS' if plan['evidence_mismatch'] else ''}")
    print(f"  ledger change   qty {plan['qty_adjustment']:+g}, cash {plan['cash_adjustment']:+.2f}, realized P&L "
          f"{plan['realized_adjustment']:+.2f}")
    print(f"  position        {held:g} @ {avg:g} -> {new_qty:g} @ {_fmt(new_avg)}")


def main(argv=None, db_path=None):
    p = argparse.ArgumentParser(description="Release orders the trading engine cannot reconcile.")
    sub = p.add_subparsers(dest="cmd")
    sp = sub.add_parser("release")
    sp.add_argument("order_id", type=int)
    sp.add_argument("--broker-filled-qty", type=float, required=True,
                    help="quantity the BROKER shows as filled for this order")
    sp.add_argument("--note", required=True, help="who checked what at the broker, and why")
    sp.add_argument("--confirm", action="store_true", help="actually change the database (default: dry run)")
    dp = sub.add_parser("disputes", help="list fill disputes with their evidence")
    dp.add_argument("--all", action="store_true", help="include resolved disputes")
    dp.add_argument("--order", type=int, help="only this order")
    rp = sub.add_parser("resolve", help="audited resolution of a disputed fill (owner policy P-8)")
    rp.add_argument("order_id", type=int)
    rp.add_argument("--broker-status", required=True, help="the order's FINAL status at the broker")
    rp.add_argument("--broker-filled-qty", type=float, required=True, help="total filled quantity at the broker")
    rp.add_argument("--broker-avg-price", type=float, help="average fill price at the broker (required if QTY > 0)")
    rp.add_argument("--operator", required=True, help="who checked the broker")
    rp.add_argument("--note", required=True, help="what was checked at the broker (order page, fill activities)")
    rp.add_argument("--evidence-differs", action="store_true",
                    help="your figures differ from the broker's last recorded report; explain why in --note")
    rp.add_argument("--confirm", action="store_true", help="actually change the database (default: dry run)")
    a = p.parse_args(argv)

    if a.cmd is None:
        _print_open(db_path)
        return 0
    if a.cmd == "disputes":
        _print_disputes(db_path, include_resolved=a.all, order_id=a.order)
        return 0
    if a.cmd == "resolve":
        return _resolve(a, db_path)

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


def _resolve(a, db_path):
    args = (a.order_id, a.broker_status, a.broker_filled_qty, a.broker_avg_price)
    try:
        plan = portfolio.plan_fill_dispute_resolution(*args, allow_evidence_mismatch=a.evidence_differs,
                                                      db_path=db_path)
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 1
    _print_plan(plan)
    if not a.confirm:
        print("DRY RUN: nothing changed. Check every figure against the broker, then add --confirm.")
        return 0
    try:
        # The plan printed above must be exactly what is applied: the resolution
        # recomputes it inside its transaction and refuses if anything changed.
        # The journal row is written in that same transaction.
        plan = portfolio.resolve_fill_dispute(*args, operator=a.operator, note=a.note,
                                              allow_evidence_mismatch=a.evidence_differs, db_path=db_path,
                                              expected=plan)
    except (ValueError, portfolio.FillAlreadyApplied) as e:
        print(f"REFUSED: {e}")
        return 1
    print(f"Resolved dispute #{plan['dispute_id']}: order #{plan['order_id']} is now {plan['final_status']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
