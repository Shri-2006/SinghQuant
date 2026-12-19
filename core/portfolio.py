"""
Strategy-level portfolio ledger.

WHY THIS EXISTS (ENGINEERING_AUDIT.md issues C-02 / C-03)
---------------------------------------------------------
All strategies share one Alpaca paper account. Alpaca positions are
account-wide and carry no notion of which bot bought them. Before the audit,
every strategy sized, valued, stopped-out and kill-switched against the
ACCOUNT's positions and equity, so:
  * a kill switch in one bot liquidated every bot's holdings,
  * a strategy could sell inventory it never bought,
  * "drawdown" was account equity versus one strategy's notional capital.

This module keeps, per strategy, in SQLite:
  * positions      : qty, average entry and last accepted mark per symbol that THIS strategy owns
  * strategy_state : the strategy's own cash budget, peak equity, kill-switch state
  * signal_state   : last bar/action per symbol (anti-churn state machine)
  * orders         : BROKER orders this strategy submitted (broker semantics only)
  * ledger_events  : the journal of EVERY inventory/cash mutation and why
                     (FILL = broker fill, ADOPT = migration, WRITE_OFF_DRIFT =
                     manual reconciliation of a flagged discrepancy, R-1). Third pass T-01/T-05: internal
                     accounting events are never represented as broker orders
                     or fills, and can never increase equity.

Strategy equity = cash_budget + sum(qty * mark_price). All quantities are in
shares (or coins). Dollars never enter the `qty` fields.
"""
import math
from datetime import datetime, timezone

from core.config import CAPITAL
from core.logger import db_connection, utc_now_iso, is_readonly

EVENT_FILL = "FILL"
EVENT_ADOPT = "ADOPT"
EVENT_WRITE_OFF_DRIFT = "WRITE_OFF_DRIFT"
EVENT_DISPUTE_RESOLUTION = "DISPUTE_RESOLUTION"   # owner policy P-8: an operator's audited correction

# Owner policy P-8: the local order status of a DISPUTED fill (the broker's report
# contradicts what is booked). Open, so it keeps its budget reservation and, through
# execution.UNVERIFIED_LOCAL_STATUSES, blocks every new entry of its strategy.
DISPUTED_STATUS = "inconsistent_fill"
# Broker statuses after which an order can never fill again.
BROKER_FINAL_STATUSES = ("filled", "canceled", "cancelled", "expired", "rejected")


def _now():
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Strategy state (cash budget, peak equity, kill switch)
# ---------------------------------------------------------------------------

def ensure_strategy_state(strategy, db_path=None):
    """Creates the state row for a strategy on first use (cash = CAPITAL). No-op when read-only."""
    if is_readonly():
        return
    with db_connection(db_path) as conn:
        row = conn.execute('SELECT strategy FROM strategy_state WHERE strategy = ?',
                           (strategy,)).fetchone()
        if row is None:
            conn.execute('''INSERT INTO strategy_state
                            (strategy, cash_budget, peak_equity, last_equity, critical_streak, halted, halted_reason, updated_at)
                            VALUES (?,?,?,?,0,0,NULL,?)''',
                         (strategy, CAPITAL[strategy], CAPITAL[strategy], CAPITAL[strategy], utc_now_iso()))


def get_strategy_state(strategy, db_path=None):
    ensure_strategy_state(strategy, db_path)
    with db_connection(db_path) as conn:
        row = conn.execute('''SELECT cash_budget, peak_equity, last_equity, critical_streak, halted, halted_reason,
                                     suspect_streak
                              FROM strategy_state WHERE strategy = ?''', (strategy,)).fetchone()
    if row is None:   # read-only reader before the strategy ever ran: report the configured start state
        row = (CAPITAL[strategy], CAPITAL[strategy], CAPITAL[strategy], 0, 0, None, 0)
    return {
        "cash_budget": row[0], "peak_equity": row[1], "last_equity": row[2],
        "critical_streak": row[3], "halted": bool(row[4]), "halted_reason": row[5],
        "suspect_streak": int(row[6] or 0),
    }


def update_strategy_state(strategy, db_path=None, **fields):
    ensure_strategy_state(strategy, db_path)
    allowed = {"cash_budget", "peak_equity", "last_equity", "critical_streak", "halted", "halted_reason",
               "suspect_streak"}
    bad = set(fields) - allowed
    if bad:
        raise ValueError(f"unknown strategy_state fields: {bad}")
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields)
    vals = [int(v) if k == "halted" else v for k, v in fields.items()]
    with db_connection(db_path) as conn:
        conn.execute(f'UPDATE strategy_state SET {sets}, updated_at = ? WHERE strategy = ?',
                     (*vals, utc_now_iso(), strategy))


def set_halted(strategy, halted, reason=None, db_path=None):
    update_strategy_state(strategy, db_path, halted=halted, halted_reason=reason)


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

def get_position(strategy, symbol, db_path=None):
    """Returns (qty, avg_entry_price, opened_at) owned by this strategy; (0.0, 0.0, None) if none."""
    with db_connection(db_path) as conn:
        row = conn.execute('SELECT qty, avg_entry_price, opened_at FROM positions WHERE strategy = ? AND symbol = ?',
                           (strategy, symbol)).fetchone()
    if row is None:
        return 0.0, 0.0, None
    return float(row[0]), float(row[1]), row[2]


def get_position_qty(strategy, symbol, db_path=None):
    return get_position(strategy, symbol, db_path)[0]


def list_positions(strategy, db_path=None):
    """Returns {symbol: (qty, avg_entry_price, opened_at)} for this strategy."""
    with db_connection(db_path) as conn:
        rows = conn.execute('SELECT symbol, qty, avg_entry_price, opened_at FROM positions WHERE strategy = ? AND qty > 0',
                            (strategy,)).fetchall()
    return {r[0]: (float(r[1]), float(r[2]), r[3]) for r in rows}


def get_last_marks(strategy, db_path=None):
    """{symbol: last accepted mark price} for this strategy's positions (None if never marked)."""
    with db_connection(db_path) as conn:
        rows = conn.execute('SELECT symbol, last_mark FROM positions WHERE strategy = ? AND qty > 0', (strategy,)).fetchall()
    return {r[0]: (float(r[1]) if r[1] is not None else None) for r in rows}


def set_last_marks(strategy, marks, db_path=None):
    """Records the marks that were accepted for valuation this cycle."""
    if not marks:
        return
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        for symbol, px in marks.items():
            if px is not None and px > 0:
                conn.execute('UPDATE positions SET last_mark = ?, last_mark_at = ? WHERE strategy = ? AND symbol = ?',
                             (float(px), now, strategy, symbol))


def lower_last_marks(strategy, marks, db_path=None):
    """
    Ratchet-DOWN update of last_mark (used for flagged positions, R-1): the
    reference price of a position the broker no longer shows can only move
    down, so a genuine gradual decline is followed while a single implausible
    print (beyond MARK_MAX_STEP_CHANGE) is still rejected against it.
    """
    if not marks:
        return
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        for symbol, px in marks.items():
            if px is not None and px > 0:
                conn.execute('''UPDATE positions SET last_mark = ?, last_mark_at = ?
                                WHERE strategy = ? AND symbol = ?
                                  AND (last_mark IS NULL OR last_mark > ?)''',
                             (float(px), now, strategy, symbol, float(px)))


def total_ledger_qty(symbol, exclude_strategy=None, db_path=None):
    """
    Total quantity of `symbol` claimed by every strategy's ledger (optionally
    excluding one). Used by the execution layer to make sure the sum of all
    ledgers never exceeds what the shared account holds (second-pass S-03).
    Quantity FLAGGED as missing at the broker (remediation R-1) is not a claim
    on the account's shares: it is excluded, so a vanished position in one
    strategy cannot block another strategy from selling what it really owns.
    """
    claim = 'COALESCE(SUM(qty - COALESCE(discrepancy_qty, 0)), 0)'
    with db_connection(db_path) as conn:
        if exclude_strategy is None:
            row = conn.execute(f'SELECT {claim} FROM positions WHERE symbol = ?', (symbol,)).fetchone()
        else:
            row = conn.execute(f'SELECT {claim} FROM positions WHERE symbol = ? AND strategy != ?',
                               (symbol, exclude_strategy)).fetchone()
    return max(0.0, float(row[0] or 0.0))


# ---------------------------------------------------------------------------
# Discrepancy flags (remediation R-1, owner decision D1 option B)
#
# When the broker no longer holds (part of) a quantity this strategy's ledger
# owns, the missing quantity is FLAGGED on the position row. Nothing else
# changes: qty, average entry, cash and ownership are preserved, no loss is
# realized, and nothing is journaled as a fill or write-off. A human resolves
# the flag with tools/reconcile_position.py. Flagged quantity is valued
# conservatively (see strategy_equity) and is not a claim on account shares.
# ---------------------------------------------------------------------------

def get_discrepancies(strategy=None, db_path=None):
    """{(strategy, symbol): {...}} for every position with a flagged quantity."""
    sql = ('''SELECT strategy, symbol, qty, avg_entry_price, last_mark, discrepancy_qty, discrepancy_reason,
                     discrepancy_since, discrepancy_alerted
              FROM positions WHERE discrepancy_qty IS NOT NULL AND discrepancy_qty > 0''')
    params = ()
    if strategy:
        sql += ' AND strategy = ?'
        params = (strategy,)
    with db_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return {(r[0], r[1]): {"qty": float(r[2]), "avg_entry_price": float(r[3]),
                           "last_mark": None if r[4] is None else float(r[4]),
                           "missing_qty": float(r[5]), "reason": r[6], "since": r[7], "alerted": bool(r[8])}
            for r in rows}


def get_discrepancy_qty(strategy, symbol, db_path=None):
    with db_connection(db_path) as conn:
        row = conn.execute('SELECT discrepancy_qty FROM positions WHERE strategy = ? AND symbol = ?',
                           (strategy, symbol)).fetchone()
    return float(row[0]) if row and row[0] is not None else 0.0


def flag_discrepancy(strategy, symbol, missing_qty, reason, db_path=None):
    """
    Flags `missing_qty` of this strategy's `symbol` as not held at the broker.
    Never changes qty, cost, cash or ownership. Returns True when the flag is
    new or its quantity changed (callers log/alert only on change).
    """
    missing_qty = float(missing_qty)
    with db_connection(db_path) as conn:
        row = conn.execute('SELECT qty, discrepancy_qty FROM positions WHERE strategy = ? AND symbol = ?',
                           (strategy, symbol)).fetchone()
        if row is None or missing_qty <= 0:
            return False
        missing_qty = min(missing_qty, float(row[0]))
        old = float(row[1]) if row[1] is not None else 0.0
        if old > 0 and abs(old - missing_qty) <= 1e-9 * max(1.0, old):
            return False
        now = utc_now_iso()
        if old > 0:
            conn.execute('''UPDATE positions SET discrepancy_qty = ?, discrepancy_reason = ?, discrepancy_alerted = 0
                            WHERE strategy = ? AND symbol = ?''', (missing_qty, reason, strategy, symbol))
        else:
            conn.execute('''UPDATE positions SET discrepancy_qty = ?, discrepancy_reason = ?, discrepancy_since = ?,
                            discrepancy_alerted = 0 WHERE strategy = ? AND symbol = ?''',
                         (missing_qty, reason, now, strategy, symbol))
    return True


def clear_discrepancy(strategy, symbol, db_path=None):
    """Removes a flag (the broker holds the quantity again, or a human resolved it). Returns True if one existed."""
    with db_connection(db_path) as conn:
        cur = conn.execute('''UPDATE positions SET discrepancy_qty = NULL, discrepancy_reason = NULL,
                               discrepancy_since = NULL, discrepancy_alerted = 0
                               WHERE strategy = ? AND symbol = ? AND discrepancy_qty IS NOT NULL''', (strategy, symbol))
        return cur.rowcount > 0


def mark_discrepancy_alerted(strategy, symbol, db_path=None):
    with db_connection(db_path) as conn:
        conn.execute('UPDATE positions SET discrepancy_alerted = 1 WHERE strategy = ? AND symbol = ?', (strategy, symbol))


def conservative_price(*prices):
    """Lowest valid (finite, positive) price among the candidates, or None."""
    valid = []
    for p in prices:
        try:
            p = float(p)
        except (TypeError, ValueError):
            continue
        if math.isfinite(p) and p > 0:
            valid.append(p)
    return min(valid) if valid else None


def _insert_event(conn, strategy, symbol, event_type, qty_delta, cash_delta, price, avg_entry_before,
                  qty_before, qty_after, reason, broker_order_id=None, extra=None):
    conn.execute('''INSERT INTO ledger_events (timestamp, strategy, symbol, event_type, qty_delta, cash_delta, price,
                                               avg_entry_before, qty_before, qty_after, reason, broker_order_id, extra)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                 (utc_now_iso(), strategy, symbol, event_type, float(qty_delta), float(cash_delta),
                  None if price is None else float(price), float(avg_entry_before), float(qty_before),
                  float(qty_after), reason, broker_order_id, extra))


class FillAlreadyApplied(Exception):
    """
    Raised by apply_fill(expected_filled_qty=...) when the order row no longer
    holds the filled quantity the caller read: another reconciliation (thread,
    process, restart) booked this fill first. Nothing was written.
    """


def apply_fill(strategy, symbol, side, filled_qty, fill_price, db_path=None, order_update=None,
               broker_order_id=None, reason=None, expected_filled_qty=None, expected_status=None):
    """
    Applies a BROKER fill to the strategy ledger and its cash budget.
    side: "buy" | "sell". filled_qty is a share/coin quantity (never dollars).
    Returns realized pnl in dollars for sells (0.0 for buys).
    Raises ValueError if a sell exceeds the owned quantity: the ledger never
    goes negative, because this system does not short.

    This function is for broker fills ONLY. Internal reconciliation must use
    write_off(), which cannot credit proceeds above mark or cost (third pass T-01).

    order_update: optional (order_row_id, status, total_filled_qty, filled_avg_price)
    written in the SAME transaction, so a crash can never leave a fill applied
    to the ledger but not recorded on the order (or vice versa): second-pass S-05.

    expected_filled_qty (fourth pass F-11): with order_update, the filled
    quantity the caller read from the order row before computing this fill.
    The ledger is changed only if the row still holds it (compare-and-set in
    one BEGIN IMMEDIATE transaction); otherwise FillAlreadyApplied is raised
    and nothing is written. Two reconciliations of the same broker response can
    therefore never book the same shares twice.

    Review R3: with order_update, a row that is already terminal is never
    written (FillAlreadyApplied), and `expected_status` adds the row's status
    to the compare-and-set, because a quantity-only check cannot see a status
    change that kept the quantity. The order's broker id is filled in (never
    replaced) in the same transaction.

    Non-finite quantities or prices raise ValueError: NaN compares false with
    everything, so `NaN <= 0` used to let it straight into the ledger.
    """
    filled_qty = float(filled_qty)
    fill_price = float(fill_price)
    if not (math.isfinite(filled_qty) and math.isfinite(fill_price)):
        raise ValueError(f"{strategy} {symbol}: non-finite fill {filled_qty!r} @ {fill_price!r} refused")
    if filled_qty <= 0 or fill_price <= 0:
        return 0.0
    ensure_strategy_state(strategy, db_path)
    realized = 0.0
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if order_update is not None:
            oid, ostatus, ofq, ofp = order_update
            cur_row = conn.execute('SELECT filled_qty, status FROM orders WHERE id = ?', (oid,)).fetchone()
            if cur_row is None:
                raise FillAlreadyApplied(f"order {oid} does not exist")
            current, cur_status = float(cur_row[0] or 0.0), str(cur_row[1] or "").lower()
            if cur_status in TERMINAL_ORDER_STATUSES:
                raise FillAlreadyApplied(f"order {oid} is already {cur_status}")
            if expected_filled_qty is not None and \
                    abs(current - float(expected_filled_qty)) > 1e-9 * max(1.0, abs(current)):
                raise FillAlreadyApplied(f"order {oid}: filled_qty is {current}, expected {expected_filled_qty}")
            if expected_status is not None and cur_status != str(expected_status).lower():
                raise FillAlreadyApplied(f"order {oid}: status is {cur_status}, expected {expected_status}")
            conn.execute('''UPDATE orders SET status = ?, filled_qty = ?, filled_avg_price = COALESCE(?, filled_avg_price),
                            broker_order_id = COALESCE(broker_order_id, ?), updated_at = ? WHERE id = ?''',
                         (ostatus, float(ofq), ofp, broker_order_id, now, oid))
            if cur_status == DISPUTED_STATUS:
                # Owner policy P-8: this booking comes from a broker report that is
                # consistent in itself and with what was booked before; afterwards the
                # booked quantity and cost equal the broker's. The dispute ends here,
                # in the same transaction, with the report as its final evidence.
                _close_dispute(conn, oid, "resolved_auto", "booked from a consistent broker report", None, None,
                               ostatus, float(ofq), ofp, now,
                               evidence=dict(source="broker_report", broker_status=ostatus, broker_qty=float(ofq),
                                             broker_avg=ofp, detail="consistent report; fill booked"))
        row = conn.execute('SELECT qty, avg_entry_price, opened_at FROM positions WHERE strategy = ? AND symbol = ?',
                           (strategy, symbol)).fetchone()
        qty, avg, opened_at = (float(row[0]), float(row[1]), row[2]) if row else (0.0, 0.0, None)
        cash = conn.execute('SELECT cash_budget FROM strategy_state WHERE strategy = ?', (strategy,)).fetchone()[0]

        if side == "buy":
            new_qty = qty + filled_qty
            new_avg = (qty * avg + filled_qty * fill_price) / new_qty
            cash_delta = -filled_qty * fill_price
            cash += cash_delta
            if row is None:
                conn.execute('INSERT INTO positions (strategy, symbol, qty, avg_entry_price, opened_at, updated_at) VALUES (?,?,?,?,?,?)',
                             (strategy, symbol, new_qty, new_avg, now, now))
            else:
                conn.execute('UPDATE positions SET qty = ?, avg_entry_price = ?, updated_at = ? WHERE strategy = ? AND symbol = ?',
                             (new_qty, new_avg, now, strategy, symbol))
            _insert_event(conn, strategy, symbol, EVENT_FILL, +filled_qty, cash_delta, fill_price, avg, qty, new_qty,
                          reason or "broker buy fill", broker_order_id)
        elif side == "sell":
            # Tolerate float noise from broker rounding, never a real oversell.
            if filled_qty > qty * (1 + 1e-6) + 1e-9:
                raise ValueError(f"{strategy} cannot sell {filled_qty} {symbol}: owns only {qty}")
            filled_qty = min(filled_qty, qty)
            realized = filled_qty * (fill_price - avg)
            cash_delta = filled_qty * fill_price
            cash += cash_delta
            new_qty = qty - filled_qty
            if new_qty <= 1e-9:
                new_qty = 0.0
                conn.execute('DELETE FROM positions WHERE strategy = ? AND symbol = ?', (strategy, symbol))
            else:
                # A sell only ever sells what the broker holds, never the flagged
                # remainder; the flag can at most equal what is left (R-1).
                conn.execute('''UPDATE positions SET qty = ?, updated_at = ?,
                                discrepancy_qty = CASE WHEN discrepancy_qty IS NOT NULL AND discrepancy_qty > ?
                                                       THEN ? ELSE discrepancy_qty END
                                WHERE strategy = ? AND symbol = ?''',
                             (new_qty, now, new_qty, new_qty, strategy, symbol))
            _insert_event(conn, strategy, symbol, EVENT_FILL, -filled_qty, cash_delta, fill_price, avg, qty, new_qty,
                          reason or "broker sell fill", broker_order_id, extra=f"realized={realized:.6f}")
        else:
            raise ValueError(f"unknown side {side!r}")

        conn.execute('UPDATE strategy_state SET cash_budget = ?, updated_at = ? WHERE strategy = ?',
                     (cash, now, strategy))
    return realized


def adopt_position(strategy, symbol, qty, avg_entry_price, db_path=None):
    """
    Records a position that already exists at the broker as owned by a
    strategy (used once when migrating an old database). Debits the cash
    budget at the entry price so equity stays consistent. Journaled as ADOPT.
    """
    qty = float(qty)
    avg_entry_price = float(avg_entry_price)
    # NaN compares false with everything, so `NaN <= 0` let it through (review R2).
    if not (math.isfinite(qty) and math.isfinite(avg_entry_price) and qty > 0 and avg_entry_price > 0):
        return
    ensure_strategy_state(strategy, db_path)
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        row = conn.execute('SELECT qty, avg_entry_price FROM positions WHERE strategy = ? AND symbol = ?',
                           (strategy, symbol)).fetchone()
        old_qty, old_avg = (float(row[0]), float(row[1])) if row else (0.0, 0.0)
        new_qty = old_qty + qty
        new_avg = (old_qty * old_avg + qty * avg_entry_price) / new_qty
        cash = conn.execute('SELECT cash_budget FROM strategy_state WHERE strategy = ?', (strategy,)).fetchone()[0]
        cash_delta = -qty * avg_entry_price
        if row is None:
            conn.execute('INSERT INTO positions (strategy, symbol, qty, avg_entry_price, opened_at, updated_at) VALUES (?,?,?,?,?,?)',
                         (strategy, symbol, new_qty, new_avg, now, now))
        else:
            conn.execute('UPDATE positions SET qty = ?, avg_entry_price = ?, updated_at = ? WHERE strategy = ? AND symbol = ?',
                         (new_qty, new_avg, now, strategy, symbol))
        conn.execute('UPDATE strategy_state SET cash_budget = ?, updated_at = ? WHERE strategy = ?',
                     (cash + cash_delta, now, strategy))
        _insert_event(conn, strategy, symbol, EVENT_ADOPT, +qty, cash_delta, avg_entry_price, old_avg, old_qty, new_qty,
                      "adopted pre-existing broker position into the ledger")


def write_off(strategy, symbol, qty, mark_price, reason, account_qty_observed=None, others_claim=None, db_path=None):
    """
    INTERNAL reconciliation: removes `qty` of `symbol` from the strategy's
    ledger because the shares are no longer at the broker under this
    strategy's claim (sold outside the system, legacy close_all, manual trade).
    Remediation R-1 (owner decision D1-B): the engine never calls this. It is
    reached only through execution.manual_write_off, i.e. a human running
    tools/reconcile_position.py, and it reduces the position's flag.

    No broker fill occurred, so this must never masquerade as one:
      * cash is credited at min(mark, average entry): equity can never INCREASE
        and no positive realized P&L can ever be created by an internal event
        (third pass T-01). Any unrealized gain on the written-off shares is
        forfeited; any unrealized loss is realized.
      * the mutation is journaled in ledger_events as WRITE_OFF_DRIFT with the
        observed broker quantity and other strategies' claims (T-05), with no
        broker_order_id, so it can never be mistaken for a fill.
    Returns (cash_credited, realized_estimate).
    """
    qty = float(qty)
    if qty <= 0:
        return 0.0, 0.0
    ensure_strategy_state(strategy, db_path)
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        row = conn.execute('SELECT qty, avg_entry_price FROM positions WHERE strategy = ? AND symbol = ?',
                           (strategy, symbol)).fetchone()
        if row is None:
            return 0.0, 0.0
        owned, avg = float(row[0]), float(row[1])
        qty = min(qty, owned)
        try:
            mark = float(mark_price)
        except (TypeError, ValueError):
            mark = float("nan")
        basis = avg if not (math.isfinite(mark) and mark > 0) else min(mark, avg)
        cash_delta = qty * basis
        realized = qty * (basis - avg)           # <= 0 by construction
        new_qty = owned - qty
        cash = conn.execute('SELECT cash_budget FROM strategy_state WHERE strategy = ?', (strategy,)).fetchone()[0]
        if new_qty <= 1e-9:
            new_qty = 0.0
            conn.execute('DELETE FROM positions WHERE strategy = ? AND symbol = ?', (strategy, symbol))
        else:
            # The written-off quantity comes out of the flagged quantity first (R-1).
            conn.execute('''UPDATE positions SET qty = ?, updated_at = ?,
                            discrepancy_qty = CASE WHEN discrepancy_qty IS NULL OR discrepancy_qty - ? <= 1e-12
                                                   THEN NULL ELSE discrepancy_qty - ? END
                            WHERE strategy = ? AND symbol = ?''',
                         (new_qty, now, qty, qty, strategy, symbol))
        conn.execute('UPDATE strategy_state SET cash_budget = ?, updated_at = ? WHERE strategy = ?',
                     (cash + cash_delta, now, strategy))
        _insert_event(conn, strategy, symbol, EVENT_WRITE_OFF_DRIFT, -qty, cash_delta, basis, avg, owned, new_qty,
                      reason, None,
                      extra=f"mark={mark_price} account_qty={account_qty_observed} others_claim={others_claim} realized_estimate={realized:.6f}")
    return cash_delta, realized


def list_ledger_events(strategy=None, symbol=None, event_type=None, db_path=None):
    """Journal rows (dicts) in insertion order, optionally filtered."""
    clauses, params = [], []
    if strategy:
        clauses.append("strategy = ?"); params.append(strategy)
    if symbol:
        clauses.append("symbol = ?"); params.append(symbol)
    if event_type:
        clauses.append("event_type = ?"); params.append(event_type)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    cols = ["id", "timestamp", "strategy", "symbol", "event_type", "qty_delta", "cash_delta", "price",
            "avg_entry_before", "qty_before", "qty_after", "reason", "broker_order_id", "extra"]
    with db_connection(db_path) as conn:
        rows = conn.execute(f'SELECT {", ".join(cols)} FROM ledger_events {where} ORDER BY id', params).fetchall()
    return [dict(zip(cols, r)) for r in rows]


# ---------------------------------------------------------------------------
# Equity and drawdown
# ---------------------------------------------------------------------------

def strategy_equity(strategy, mark_prices, db_path=None):
    """
    Strategy equity = own cash budget + own positions at `mark_prices`.
    mark_prices: {symbol: price}. Symbols without a mark are valued at their
    last accepted mark, or at average entry if never marked (never at zero,
    which would fake a drawdown; see audit issue C-03).
    Returns (equity, positions_value, missing_marks).
    """
    state = get_strategy_state(strategy, db_path)
    with db_connection(db_path) as conn:
        rows = conn.execute('''SELECT symbol, qty, avg_entry_price, last_mark, discrepancy_qty
                                FROM positions WHERE strategy = ? AND qty > 0''', (strategy,)).fetchall()
    value = 0.0
    missing = []
    for symbol, qty, avg, last_mark, flagged in rows:
        qty, avg = float(qty), float(avg)
        flagged = min(qty, float(flagged)) if flagged else 0.0
        px = mark_prices.get(symbol)
        if px is None or not (px > 0):
            missing.append(symbol)
            px = last_mark or avg
        # Flagged quantity (not at the broker) is valued at the LOWEST of the
        # current mark, the last accepted mark and the average entry: an
        # unrealized gain on shares we cannot see is never counted, a loss is.
        # No loss is realized and cash is unchanged (remediation R-1).
        flag_px = conservative_price(px, last_mark, avg) if flagged else 0.0
        value += (qty - flagged) * px + flagged * flag_px
    return state["cash_budget"] + value, value, missing


# ---------------------------------------------------------------------------
# Signal / anti-churn state
# ---------------------------------------------------------------------------

def get_signal_state(strategy, symbol, db_path=None):
    with db_connection(db_path) as conn:
        row = conn.execute('SELECT last_bar, last_action, last_action_at FROM signal_state WHERE strategy = ? AND symbol = ?',
                           (strategy, symbol)).fetchone()
    if row is None:
        return {"last_bar": None, "last_action": None, "last_action_at": None}
    return {"last_bar": row[0], "last_action": row[1], "last_action_at": row[2]}


def set_signal_state(strategy, symbol, last_bar, last_action, db_path=None):
    with db_connection(db_path) as conn:
        conn.execute('''INSERT INTO signal_state (strategy, symbol, last_bar, last_action, last_action_at)
                        VALUES (?,?,?,?,?)
                        ON CONFLICT(strategy, symbol) DO UPDATE SET
                            last_bar = excluded.last_bar,
                            last_action = excluded.last_action,
                            last_action_at = excluded.last_action_at''',
                     (strategy, symbol, None if last_bar is None else str(last_bar), last_action, utc_now_iso()))


# ---------------------------------------------------------------------------
# Orders (BROKER orders only; internal accounting never appears here)
# ---------------------------------------------------------------------------

# Remediation R-4: an order is OPEN unless its status is known to be FINAL.
# The old allow-list missed broker states such as pending_cancel,
# pending_replace, calculated, done_for_day, stopped and suspended; a fill
# arriving after them was never booked. Anything not listed here (including
# "submitting", "unresolved" and "awaiting_fill_price", second-pass S-01) is
# reconciled every cycle, keeps blocking duplicate orders for the symbol and
# keeps reserving budget.
# "unresolved_stale" is no longer written (fourth pass F-07) but stays terminal
# for rows an older version wrote. "released_manual" is written only by
# tools/reconcile_order.py after a human checked the order at the broker.
TERMINAL_ORDER_STATUSES = ("filled", "canceled", "cancelled", "expired", "rejected", "replaced",
                           "unknown_at_broker", "reconcile_error", "unresolved_stale", "released_manual")


def is_open_status(status):
    return str(status).lower() not in TERMINAL_ORDER_STATUSES


def record_order(strategy, symbol, side, requested_qty, signal_price, status, broker_order_id=None,
                 filled_qty=0.0, filled_avg_price=None, reason=None, client_order_id=None, db_path=None):
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        cur = conn.execute('''INSERT INTO orders (strategy, symbol, side, requested_qty, signal_price, broker_order_id,
                                                  status, filled_qty, filled_avg_price, reason, submitted_at, updated_at, client_order_id)
                              VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                           (strategy, symbol, side, float(requested_qty), signal_price, broker_order_id,
                            status, float(filled_qty or 0.0), filled_avg_price, reason, now, now, client_order_id))
        return cur.lastrowid


# ---------------------------------------------------------------------------
# Strategy budget (remediation R-3)
#
# A strategy may only commit cash its own budget still has:
#     available = cash_budget - notional of this strategy's OPEN buy orders
# (unfilled quantity x signal price). The check and the order row that
# reserves the cash are written in ONE `BEGIN IMMEDIATE` transaction, so two
# threads or two processes on the same database cannot both pass the check
# against the same dollars.
# ---------------------------------------------------------------------------

BUDGET_TOLERANCE = 1e-6


def _reserved_buy_notional(conn, strategy):
    placeholders = ",".join("?" for _ in TERMINAL_ORDER_STATUSES)
    row = conn.execute(f'''SELECT COALESCE(SUM(MAX(requested_qty - filled_qty, 0) *
                                           COALESCE(signal_price, filled_avg_price, 0)), 0)
                            FROM orders WHERE strategy = ? AND side = 'buy'
                              AND LOWER(status) NOT IN ({placeholders})''',
                       (strategy, *TERMINAL_ORDER_STATUSES)).fetchone()
    return float(row[0] or 0.0)


def available_budget(strategy, db_path=None):
    """Cash this strategy may still commit: cash_budget minus open buy reservations."""
    ensure_strategy_state(strategy, db_path)
    with db_connection(db_path) as conn:
        cash = conn.execute('SELECT cash_budget FROM strategy_state WHERE strategy = ?', (strategy,)).fetchone()[0]
        return float(cash) - _reserved_buy_notional(conn, strategy)


class OrderConflict(Exception):
    """
    Raised by reserve_buy_order / reserve_sell_order when, inside the
    reservation transaction, the strategy already has an open order for the
    symbol or an order whose outcome is unknown (review R6). Nothing written.
    """


def _check_order_conflicts(conn, strategy, symbol, exclusive_symbol, blocking_statuses, exempt_ids=()):
    placeholders = ",".join("?" for _ in TERMINAL_ORDER_STATUSES)
    if exclusive_symbol:
        rows = conn.execute(f'''SELECT id, side, status FROM orders WHERE strategy = ? AND symbol = ?
                                 AND LOWER(status) NOT IN ({placeholders})''',
                            (strategy, symbol, *TERMINAL_ORDER_STATUSES)).fetchall()
        row = next((r for r in rows if r[0] not in exempt_ids), None)
        if row is not None:
            raise OrderConflict(f"{strategy} already has an open {symbol} {row[1]} order (row {row[0]}, {row[2]})")
    if blocking_statuses:
        marks = ",".join("?" for _ in blocking_statuses)
        rows = conn.execute(f'''SELECT DISTINCT symbol FROM orders WHERE strategy = ?
                                 AND LOWER(status) IN ({marks})''',
                            (strategy, *[str(b).lower() for b in blocking_statuses])).fetchall()
        if rows:
            raise OrderConflict(f"{strategy} has order(s) with an unknown broker outcome ({sorted(r[0] for r in rows)})")


def reserve_buy_order(strategy, symbol, qty, signal_price, reason=None, client_order_id=None, db_path=None,
                      exclusive_symbol=False, blocking_statuses=()):
    """
    Atomically checks the budget and records a "submitting" buy order that
    reserves qty x signal_price. Returns (order_row_id, available_before);
    order_row_id is None when the budget is insufficient (nothing written).

    Review R6: with `exclusive_symbol`, the same transaction also refuses
    (OrderConflict) when the strategy already has an open order for `symbol`;
    with `blocking_statuses`, when any of its orders is in one of them (an
    unknown outcome, R1). The earlier check in submit_and_track ran BEFORE
    this transaction, so two workers could both pass it and both submit.
    The transaction ends before any broker call.
    """
    ensure_strategy_state(strategy, db_path)
    qty = float(qty)
    try:
        price = float(signal_price)
    except (TypeError, ValueError):
        return None, 0.0
    if not (math.isfinite(price) and price > 0 and math.isfinite(qty) and qty > 0):
        return None, 0.0
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        _check_order_conflicts(conn, strategy, symbol, exclusive_symbol, blocking_statuses)
        cash = conn.execute('SELECT cash_budget FROM strategy_state WHERE strategy = ?', (strategy,)).fetchone()[0]
        available = float(cash) - _reserved_buy_notional(conn, strategy)
        if qty * price > available + BUDGET_TOLERANCE:
            return None, available
        cur = conn.execute('''INSERT INTO orders (strategy, symbol, side, requested_qty, signal_price, broker_order_id,
                                                  status, filled_qty, filled_avg_price, reason, submitted_at, updated_at,
                                                  client_order_id)
                              VALUES (?,?,?,?,?,NULL,'submitting',0,NULL,?,?,?,?)''',
                           (strategy, symbol, "buy", qty, price, reason, now, now, client_order_id))
        return cur.lastrowid, available


def reserve_sell_order(strategy, symbol, qty, signal_price, reason=None, client_order_id=None, db_path=None):
    """
    Review R6, sell side: in ONE transaction, refuses (OrderConflict) a sell
    while the strategy has any open order for `symbol`, or for more than its
    ledger holds right now, and otherwise records the "submitting" sell row.
    Returns the order row id. Unknown outcomes on OTHER symbols never block
    a sell: exits must stay possible. The transaction ends before any broker
    call.
    """
    qty = float(qty)
    if not (math.isfinite(qty) and qty > 0):
        raise OrderConflict(f"invalid sell quantity {qty!r}")
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        _check_order_conflicts(conn, strategy, symbol, True, (), exempt_ids=_settled_disputed_buy_ids(conn, strategy, symbol))
        row = conn.execute('SELECT qty FROM positions WHERE strategy = ? AND symbol = ?', (strategy, symbol)).fetchone()
        owned = float(row[0]) if row else 0.0
        if qty > owned * (1 + 1e-6) + 1e-9:
            raise OrderConflict(f"{strategy} cannot sell {qty} {symbol}: the ledger now holds {owned}")
        cur = conn.execute('''INSERT INTO orders (strategy, symbol, side, requested_qty, signal_price, broker_order_id,
                                                  status, filled_qty, filled_avg_price, reason, submitted_at, updated_at,
                                                  client_order_id)
                              VALUES (?,?,?,?,?,NULL,'submitting',0,NULL,?,?,?,?)''',
                           (strategy, symbol, "sell", qty, signal_price, reason, now, now, client_order_id))
        return cur.lastrowid


def update_order(order_row_id, status, filled_qty=None, filled_avg_price=None, broker_order_id=None, db_path=None,
                 expected_status=None, expected_filled_qty=None):
    """
    Changes an order row. Returns True if it was changed.

    Review R3: the check and the write are one BEGIN IMMEDIATE transaction on
    the row as it is NOW:
      * a row that is already terminal is never changed here (a stale broker
        snapshot used to reopen a filled order);
      * with `expected_status` / `expected_filled_qty`, nothing is written
        unless the row still holds what the caller read (compare-and-set), so
        a decision computed from an outdated row never overwrites a newer one.
    """
    if str(status).lower() == DISPUTED_STATUS:
        raise ValueError("an order is disputed only through mark_disputed(), which records the evidence (P-8)")
    with db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute('SELECT status, filled_qty FROM orders WHERE id = ?', (order_row_id,)).fetchone()
        if row is None:
            return False
        cur_status, cur_filled = str(row[0] or "").lower(), float(row[1] or 0.0)
        if cur_status in TERMINAL_ORDER_STATUSES:
            return False
        if cur_status == DISPUTED_STATUS:
            # Owner policy P-8: a dispute ends only through a consistent booking,
            # resolve_dispute_consistent() or resolve_fill_dispute(). A failed lookup,
            # a not-found answer or a report without a price must never erase it.
            return False
        if expected_status is not None and cur_status != str(expected_status).lower():
            return False
        if expected_filled_qty is not None and \
                abs(cur_filled - float(expected_filled_qty)) > 1e-9 * max(1.0, abs(cur_filled)):
            return False
        conn.execute('''UPDATE orders SET status = ?,
                            filled_qty = COALESCE(?, filled_qty),
                            filled_avg_price = COALESCE(?, filled_avg_price),
                            broker_order_id = COALESCE(?, broker_order_id),
                            updated_at = ?
                        WHERE id = ?''',
                     (status, filled_qty, filled_avg_price, broker_order_id, utc_now_iso(), order_row_id))
        return True


def order_state(order_row_id, db_path=None):
    """(status, filled_qty, filled_avg_price) of an order row as stored now, or None."""
    with db_connection(db_path) as conn:
        row = conn.execute('SELECT status, filled_qty, filled_avg_price FROM orders WHERE id = ?',
                           (order_row_id,)).fetchone()
    if row is None:
        return None
    return str(row[0] or ""), float(row[1] or 0.0), (None if row[2] is None else float(row[2]))


# ---------------------------------------------------------------------------
# Fill disputes (owner policy P-8)
#
# A broker fill report that contradicts what is booked (no readable quantity,
# an overfill, a fill that cannot be booked, a final report revising the cost
# of booked shares, ...) puts the order in DISPUTED_STATUS and opens ONE dispute
# row. The order stays open: it keeps its budget reservation and blocks every
# new entry of its strategy. The dispute row keeps the evidence that opened it;
# every later observation is appended to fill_dispute_evidence (a repeat of
# the previous observation only bumps its count). A dispute ends in exactly
# two ways, each in one transaction with the order and ledger changes:
#   * resolved_auto: a broker report that is consistent and agrees with the
#     booked quantity and average (resolve_dispute_consistent), or adds
#     quantity that books cleanly (apply_fill);
#   * resolved_manual: an operator's audited resolution (resolve_fill_dispute).
# A failed lookup, a not-found answer or a report without a price never ends
# it, and update_order() / release_order_manually() refuse disputed rows.
# ---------------------------------------------------------------------------

def _open_dispute(conn, order_row_id):
    return conn.execute("SELECT id, reason FROM fill_disputes WHERE order_id = ? AND state = 'open'",
                        (order_row_id,)).fetchone()


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _same(a, b, rel=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def _add_evidence(conn, dispute_id, evidence, now):
    """Appends an observation; a repeat of the latest one only bumps its count. Returns True if new."""
    ev = dict(evidence or {})
    source = str(ev.get("source") or "unknown")
    bstatus = None if ev.get("broker_status") is None else str(ev["broker_status"]).lower()
    bqty, bavg = _num(ev.get("broker_qty")), _num(ev.get("broker_avg"))
    detail = ev.get("detail")
    last = conn.execute("""SELECT id, source, broker_status, broker_qty, broker_avg FROM fill_dispute_evidence
                           WHERE dispute_id = ? ORDER BY id DESC LIMIT 1""", (dispute_id,)).fetchone()
    if last is not None and last[1] == source and last[2] == bstatus and _same(last[3], bqty) \
            and _same(last[4], bavg):
        conn.execute("UPDATE fill_dispute_evidence SET last_seen_at = ?, times_seen = times_seen + 1 WHERE id = ?",
                     (now, last[0]))
        return False
    conn.execute("""INSERT INTO fill_dispute_evidence (dispute_id, observed_at, last_seen_at, times_seen, source,
                                                       broker_status, broker_qty, broker_avg, detail)
                    VALUES (?,?,?,1,?,?,?,?,?)""", (dispute_id, now, now, source, bstatus, bqty, bavg, detail))
    return True


def _insert_dispute(conn, order, reason, evidence, now):
    ev = dict(evidence or {})
    cur = conn.execute("""INSERT INTO fill_disputes (order_id, strategy, symbol, side, requested_qty, opened_at, reason,
                                                     booked_qty, booked_avg, broker_status, broker_qty, broker_avg)
                          VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (order["id"], order["strategy"], order["symbol"], order["side"], order["requested_qty"], now,
                        reason, float(order["filled_qty"] or 0.0), _num(order["filled_avg_price"]),
                        None if ev.get("broker_status") is None else str(ev["broker_status"]).lower(),
                        _num(ev.get("broker_qty")), _num(ev.get("broker_avg"))))
    return cur.lastrowid


def _close_dispute(conn, order_row_id, state, resolution, resolved_by, note, final_status, final_qty, final_avg, now,
                   evidence=None, qty_adjustment=0.0, cash_adjustment=0.0, realized_adjustment=0.0):
    row = _open_dispute(conn, order_row_id)
    if row is None:
        return None
    if evidence is not None:
        _add_evidence(conn, row[0], evidence, now)
    conn.execute("""UPDATE fill_disputes SET state = ?, resolved_at = ?, resolution = ?, resolved_by = ?,
                        resolution_note = ?, final_status = ?, final_qty = ?, final_avg = ?, qty_adjustment = ?,
                        cash_adjustment = ?, realized_adjustment = ? WHERE id = ?""",
                 (state, now, resolution, resolved_by, note, final_status, final_qty, final_avg,
                  float(qty_adjustment), float(cash_adjustment), float(realized_adjustment), row[0]))
    return row[0]


_ORDER_KEYS = ("id", "strategy", "symbol", "side", "requested_qty", "status", "filled_qty", "filled_avg_price",
               "broker_order_id", "client_order_id", "submitted_at")


def _order_row(conn, order_row_id):
    row = conn.execute(f"SELECT {', '.join(_ORDER_KEYS)} FROM orders WHERE id = ?", (order_row_id,)).fetchone()
    return None if row is None else dict(zip(_ORDER_KEYS, row))


def mark_disputed(order_row_id, reason, evidence, broker_order_id=None, expected_status=None,
                  expected_filled_qty=None, db_path=None):
    """
    Puts an open order into DISPUTED_STATUS and opens its dispute, or, when it is
    already disputed, appends `evidence` to the open dispute. One transaction.
    Compare-and-set like update_order. A terminal row is never touched.

    evidence: dict(source="broker_report" | "not_found" | "lookup_failed",
                   broker_status, broker_qty, broker_avg, detail).

    Returns None if nothing was written (row missing, terminal or changed),
    otherwise dict(dispute_id, opened, new_evidence, entered): `entered` is
    True when the order has just entered the disputed state.
    """
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        order = _order_row(conn, order_row_id)
        if order is None:
            return None
        cur_status = str(order["status"] or "").lower()
        if cur_status in TERMINAL_ORDER_STATUSES:
            return None
        if expected_status is not None and cur_status != str(expected_status).lower():
            return None
        cur_filled = float(order["filled_qty"] or 0.0)
        if expected_filled_qty is not None and \
                abs(cur_filled - float(expected_filled_qty)) > 1e-9 * max(1.0, abs(cur_filled)):
            return None
        entered = cur_status != DISPUTED_STATUS
        conn.execute("""UPDATE orders SET status = ?, broker_order_id = COALESCE(broker_order_id, ?), updated_at = ?
                        WHERE id = ?""", (DISPUTED_STATUS, broker_order_id, now, order_row_id))
        row = _open_dispute(conn, order_row_id)
        opened = row is None
        if opened:
            why = reason if entered else f"{reason} (dispute record created for an order already marked " \
                                         f"{DISPUTED_STATUS} without one)"
            dispute_id = _insert_dispute(conn, order, why or "fill dispute", evidence, now)
        else:
            dispute_id = row[0]
        new_evidence = _add_evidence(conn, dispute_id, evidence, now)
        return dict(dispute_id=dispute_id, opened=opened, new_evidence=new_evidence, entered=entered)


def resolve_dispute_consistent(order_row_id, broker_status, evidence, broker_order_id=None, expected_filled_qty=None,
                               db_path=None):
    """
    Automatic end of a dispute (owner policy P-8): the broker's report is
    consistent and agrees with what is booked (same quantity and, if anything is
    booked, the same average). Nothing is booked: the ledger already holds these
    figures. The order takes the broker's status and the dispute is closed as
    resolved_auto, in one transaction. Returns the dispute id (0 when the row
    had no dispute record), or None when the row is not (or no longer) disputed
    with the expected quantity.
    """
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        order = _order_row(conn, order_row_id)
        if order is None or str(order["status"] or "").lower() != DISPUTED_STATUS:
            return None
        booked = float(order["filled_qty"] or 0.0)
        if expected_filled_qty is not None and \
                abs(booked - float(expected_filled_qty)) > 1e-9 * max(1.0, abs(booked)):
            return None
        conn.execute("""UPDATE orders SET status = ?, broker_order_id = COALESCE(broker_order_id, ?), updated_at = ?
                        WHERE id = ?""", (str(broker_status).lower(), broker_order_id, now, order_row_id))
        did = _close_dispute(conn, order_row_id, "resolved_auto", "broker report agrees with the booked fill",
                             None, None, str(broker_status).lower(), booked, _num(order["filled_avg_price"]), now,
                             evidence=evidence)
        return 0 if did is None else did


def _settled_disputed_buy_ids(conn, strategy, symbol):
    """
    Ids of this strategy's disputed BUY orders for `symbol` that can no longer
    fill: some recorded broker evidence shows a final status, or the broker has
    no such order. A protective exit may sell the BOOKED shares while such a
    dispute is open (owner policy P-8): the dispute is about cost or unbooked
    shares, never about shares the ledger holds. A disputed SELL, or a disputed
    buy that may still be working at the broker, keeps blocking.
    """
    marks = ",".join("?" for _ in BROKER_FINAL_STATUSES)
    rows = conn.execute(f"""SELECT DISTINCT o.id FROM orders o
                            JOIN fill_disputes d ON d.order_id = o.id AND d.state = 'open'
                            JOIN fill_dispute_evidence e ON e.dispute_id = d.id
                            WHERE o.strategy = ? AND o.symbol = ? AND o.side = 'buy' AND LOWER(o.status) = ?
                              AND (e.source = 'not_found' OR (e.source = 'broker_report'
                                                              AND e.broker_status IN ({marks})))""",
                        (strategy, symbol, DISPUTED_STATUS, *BROKER_FINAL_STATUSES)).fetchall()
    return {r[0] for r in rows}


def exit_exempt_order_ids(strategy, symbol, db_path=None):
    with db_connection(db_path) as conn:
        return _settled_disputed_buy_ids(conn, strategy, symbol)


_DISPUTE_KEYS = ("id", "order_id", "strategy", "symbol", "side", "requested_qty", "opened_at", "reason", "booked_qty",
                 "booked_avg", "broker_status", "broker_qty", "broker_avg", "state", "resolved_at", "resolution",
                 "resolved_by", "resolution_note", "final_status", "final_qty", "final_avg", "qty_adjustment",
                 "cash_adjustment", "realized_adjustment")
_EVIDENCE_KEYS = ("id", "observed_at", "last_seen_at", "times_seen", "source", "broker_status", "broker_qty",
                  "broker_avg", "detail")


def fill_disputes(strategy=None, order_row_id=None, include_resolved=False, db_path=None):
    """Disputes (newest first) with their evidence, oldest observation first."""
    where, args = [], []
    if strategy is not None:
        where.append("strategy = ?"); args.append(strategy)
    if order_row_id is not None:
        where.append("order_id = ?"); args.append(order_row_id)
    if not include_resolved:
        where.append("state = 'open'")
    sql = f"SELECT {', '.join(_DISPUTE_KEYS)} FROM fill_disputes"
    if where:
        sql += " WHERE " + " AND ".join(where)
    with db_connection(db_path) as conn:
        out = [dict(zip(_DISPUTE_KEYS, r)) for r in conn.execute(sql + " ORDER BY id DESC", args).fetchall()]
        for d in out:
            d["evidence"] = [dict(zip(_EVIDENCE_KEYS, r)) for r in conn.execute(
                f"SELECT {', '.join(_EVIDENCE_KEYS)} FROM fill_dispute_evidence WHERE dispute_id = ? ORDER BY id",
                (d["id"],)).fetchall()]
    return out


DISPUTE_RESOLUTION_STATUSES = ("filled", "canceled", "expired", "rejected")


def _resolution_plan(conn, order_row_id, broker_status, broker_filled_qty, broker_avg_price, allow_evidence_mismatch):
    """
    What resolve_fill_dispute would change, computed from the rows as they are
    now. Raises ValueError (nothing to do or not allowed) with the reason.
    """
    order = _order_row(conn, order_row_id)
    if order is None:
        raise ValueError(f"no order with id {order_row_id}")
    if str(order["status"] or "").lower() != DISPUTED_STATUS:
        raise ValueError(f"order {order_row_id} is not disputed (status {order['status']}); nothing to resolve")
    status = str(broker_status or "").lower().replace("cancelled", "canceled")
    if status not in DISPUTE_RESOLUTION_STATUSES:
        raise ValueError(f"broker status must be the order's FINAL status at the broker, one of "
                         f"{', '.join(DISPUTE_RESOLUTION_STATUSES)}; an order still working at the broker cannot be "
                         "resolved by hand: wait for it to end, or cancel it at the broker first")
    q, req = _num(broker_filled_qty), float(order["requested_qty"] or 0.0)
    if q is None or q < 0:
        raise ValueError("broker filled quantity must be a finite number >= 0")
    tol = 1e-9 * max(1.0, req)
    if q > req * (1 + 1e-6) + 1e-9:
        raise ValueError(f"broker filled quantity {q} exceeds the {req} requested; re-check the broker's fills")
    if status == "filled" and abs(q - req) > max(tol, req * 1e-6):
        raise ValueError(f"a 'filled' order filled all {req} requested, not {q}; use canceled or expired for a "
                         "partial fill")
    if status == "rejected" and q > tol:
        raise ValueError("a rejected order filled nothing; give 0 or the correct final status")
    if q <= tol:
        q, p = 0.0, None
    else:
        p = _num(broker_avg_price)
        if p is None or p <= 0:
            raise ValueError("the broker's average fill price (a finite number > 0) is required when shares filled")
    booked, booked_avg = float(order["filled_qty"] or 0.0), _num(order["filled_avg_price"])
    if booked > tol and (booked_avg is None or booked_avg <= 0):
        raise ValueError(f"order {order_row_id} has {booked} booked without a booked price; resolve it with the owner")
    if q < booked - tol:
        raise ValueError(f"the broker shows {q} filled but {booked} is booked: this procedure never un-books shares. "
                         "Check the broker again; a real shortfall is a position discrepancy "
                         "(tools/reconcile_position.py), not a fill correction")
    if abs(q - booked) <= tol:
        q = booked
    dispute = _open_dispute(conn, order_row_id)
    recorded = None
    if dispute is not None:
        recorded = conn.execute("""SELECT broker_status, broker_qty, broker_avg, observed_at FROM fill_dispute_evidence
                                   WHERE dispute_id = ? AND source = 'broker_report' AND broker_qty IS NOT NULL
                                   ORDER BY id DESC LIMIT 1""", (dispute[0],)).fetchone()
    mismatch = False
    if recorded is not None:
        r_qty, r_avg = float(recorded[1]), _num(recorded[2])
        mismatch = abs(r_qty - q) > tol or (q > 0 and r_avg is not None and abs(r_avg - p) > 1e-6 * r_avg)
        if mismatch and not allow_evidence_mismatch:
            raise ValueError(f"your figures ({q} @ {p}) differ from the broker's last recorded report "
                             f"({recorded[0]}, {r_qty} @ {r_avg}, {recorded[3]}). Re-check the broker's fills; if "
                             "the broker has corrected them since, repeat with --evidence-differs and say so in --note")
    dq = q - booked
    cost_now = q * p if q > 0 else 0.0
    cost_booked = booked * booked_avg if booked > 0 else 0.0
    dc = cost_now - cost_booked
    strategy, symbol, side = order["strategy"], order["symbol"], str(order["side"]).lower()
    pos = conn.execute('SELECT qty, avg_entry_price FROM positions WHERE strategy = ? AND symbol = ?',
                       (strategy, symbol)).fetchone()
    held, avg_entry = (float(pos[0]), float(pos[1])) if pos else (0.0, 0.0)
    realized_adj = 0.0
    if side == "buy":
        cash_delta = -dc
        qty_delta = dq
        new_qty = held + dq
        if new_qty > 1e-9:
            new_avg = (held * avg_entry + dc) / new_qty
            if not (math.isfinite(new_avg) and new_avg > 0):
                raise ValueError(f"the correction of {dc:+.2f} exceeds the cost of the {new_qty} {symbol} still "
                                 "held; resolve it with the owner")
        else:
            # Nothing held any more: the cost correction of shares already sold is realized.
            new_qty, new_avg, realized_adj = 0.0, None, -dc
    elif side == "sell":
        if dq > held * (1 + 1e-6) + 1e-9:
            raise ValueError(f"the broker shows {dq} more {symbol} sold than booked, but the ledger holds only "
                             f"{held}: resolve the position first (tools/reconcile_position.py)")
        dq = min(dq, held)
        cash_delta = dc
        qty_delta = -dq
        new_qty = held - dq
        new_qty = 0.0 if new_qty <= 1e-9 else new_qty
        new_avg = avg_entry if new_qty > 0 else None
        realized_adj = dc - dq * avg_entry
    else:
        raise ValueError(f"unknown side {side!r}")
    return dict(order_id=order["id"], dispute_id=None if dispute is None else dispute[0],
                dispute_reason=None if dispute is None else dispute[1], strategy=strategy, symbol=symbol, side=side,
                requested_qty=req, broker_order_id=order["broker_order_id"], booked_qty=booked, booked_avg=booked_avg,
                final_status=status, final_qty=q, final_avg=p, qty_adjustment=qty_delta, cash_adjustment=cash_delta,
                realized_adjustment=realized_adj, position_before=(held, avg_entry), position_after=(new_qty, new_avg),
                recorded_evidence=None if recorded is None else dict(broker_status=recorded[0], broker_qty=recorded[1],
                                                                     broker_avg=recorded[2], observed_at=recorded[3]),
                evidence_mismatch=mismatch)


def plan_fill_dispute_resolution(order_row_id, broker_status, broker_filled_qty, broker_avg_price,
                                 allow_evidence_mismatch=False, db_path=None):
    """Dry run of resolve_fill_dispute: the changes it would make. Writes nothing."""
    with db_connection(db_path) as conn:
        return _resolution_plan(conn, order_row_id, broker_status, broker_filled_qty, broker_avg_price,
                                allow_evidence_mismatch)


def resolve_fill_dispute(order_row_id, broker_status, broker_filled_qty, broker_avg_price, operator, note,
                         allow_evidence_mismatch=False, db_path=None):
    """
    HUMAN-INITIATED, audited resolution of a disputed fill (owner policy P-8,
    tools/reconcile_order.py resolve). The operator states the order's FINAL
    figures as the broker's own fill record shows them. In ONE transaction:
      * the order takes that status, quantity and average (compare-and-set on
        the disputed row: a concurrent automatic resolution wins, this refuses);
      * the ledger books exactly the difference: unbooked shares and the cost
        (or proceeds) correction of booked ones; cash changes by the exact
        dollar difference. For a buy the correction goes into the cost basis of
        what is still held, or is realized if nothing is held any more; for a
        sell it is realized. Never a write-off: the result equals the broker;
      * a DISPUTE_RESOLUTION ledger event, an "operator" evidence row and the
        dispute's resolution (who, why, before and after) are written. The
        evidence that opened the dispute is kept unchanged.
    Refused: no open dispute, a non-final status, fewer shares than booked,
    figures that differ from the last recorded broker report (unless
    `allow_evidence_mismatch`), a sell beyond the ledger. Returns the plan.
    """
    operator, note = str(operator or "").strip(), str(note or "").strip()
    if not operator or not note:
        raise ValueError("an operator name and a note (what was checked at the broker) are required")
    now = utc_now_iso()
    with db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        plan = _resolution_plan(conn, order_row_id, broker_status, broker_filled_qty, broker_avg_price,
                                allow_evidence_mismatch)
        order = _order_row(conn, order_row_id)
        if plan["dispute_id"] is None:      # a disputed row from before schema 2: give it its record first
            plan["dispute_id"] = _insert_dispute(conn, order, "dispute record created at manual resolution "
                                                              "(none existed)", None, now)
        cur = conn.execute("""UPDATE orders SET status = ?, filled_qty = ?, filled_avg_price = COALESCE(?, filled_avg_price),
                                  updated_at = ? WHERE id = ? AND LOWER(status) = ? AND ABS(filled_qty - ?) <= ?""",
                           (plan["final_status"], plan["final_qty"], plan["final_avg"], now, order_row_id,
                            DISPUTED_STATUS, plan["booked_qty"], 1e-9 * max(1.0, plan["booked_qty"])))
        if cur.rowcount != 1:
            raise FillAlreadyApplied(f"order {order_row_id} changed while it was being resolved")
        strategy, symbol = plan["strategy"], plan["symbol"]
        held, avg_before = plan["position_before"]
        new_qty, new_avg = plan["position_after"]
        if new_qty > 0 and held > 0:
            conn.execute("""UPDATE positions SET qty = ?, avg_entry_price = ?, updated_at = ?,
                                discrepancy_qty = CASE WHEN discrepancy_qty IS NOT NULL AND discrepancy_qty > ?
                                                       THEN ? ELSE discrepancy_qty END
                            WHERE strategy = ? AND symbol = ?""",
                         (new_qty, new_avg, now, new_qty, new_qty, strategy, symbol))
        elif new_qty > 0:
            conn.execute('INSERT INTO positions (strategy, symbol, qty, avg_entry_price, opened_at, updated_at) '
                         'VALUES (?,?,?,?,?,?)', (strategy, symbol, new_qty, new_avg, now, now))
        elif held > 0:
            conn.execute('DELETE FROM positions WHERE strategy = ? AND symbol = ?', (strategy, symbol))
        ensure_row = conn.execute('SELECT cash_budget FROM strategy_state WHERE strategy = ?', (strategy,)).fetchone()
        if ensure_row is None:
            raise ValueError(f"no strategy_state row for {strategy}")
        conn.execute('UPDATE strategy_state SET cash_budget = ?, updated_at = ? WHERE strategy = ?',
                     (float(ensure_row[0]) + plan["cash_adjustment"], now, strategy))
        reason = (f"fill dispute #{plan['dispute_id']} resolved by {operator}: booked {plan['booked_qty']} @ "
                  f"{plan['booked_avg']}, broker {plan['final_status']} {plan['final_qty']} @ {plan['final_avg']}; "
                  f"{note}")
        _insert_event(conn, strategy, symbol, EVENT_DISPUTE_RESOLUTION, plan["qty_adjustment"], plan["cash_adjustment"],
                      plan["final_avg"], avg_before, held, new_qty, reason, plan["broker_order_id"],
                      extra=f"dispute={plan['dispute_id']} order={order_row_id} "
                            f"realized={plan['realized_adjustment']:.6f} evidence_mismatch={plan['evidence_mismatch']}")
        _close_dispute(conn, order_row_id, "resolved_manual", "broker figures accepted by the operator", operator, note,
                       plan["final_status"], plan["final_qty"], plan["final_avg"], now,
                       evidence=dict(source="operator", broker_status=plan["final_status"],
                                     broker_qty=plan["final_qty"], broker_avg=plan["final_avg"],
                                     detail=f"{operator}: {note}"),
                       qty_adjustment=plan["qty_adjustment"], cash_adjustment=plan["cash_adjustment"],
                       realized_adjustment=plan["realized_adjustment"])
    return plan


def release_order_manually(order_row_id, broker_filled_qty, db_path=None):
    """
    HUMAN-INITIATED release of an open order (tools/reconcile_order.py, fourth
    pass F-07). Marks it "released_manual" (terminal): it stops blocking its
    symbol and new entries, and its budget reservation ends.

    `broker_filled_qty` is what the operator saw filled AT THE BROKER. The
    release is refused unless it equals the quantity already booked locally:
    releasing an order whose fill was never booked would silently lose that
    fill (shares at the broker the ledger does not know, cash spent twice).
    Returns the released order row as a dict. Raises ValueError otherwise.
    """
    try:
        seen = float(broker_filled_qty)
    except (TypeError, ValueError):
        raise ValueError("broker filled quantity must be a number")
    if not math.isfinite(seen) or seen < 0:
        raise ValueError("broker filled quantity must be a finite number >= 0")
    with db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute('SELECT id, strategy, symbol, side, requested_qty, status, filled_qty, broker_order_id, '
                           'client_order_id, submitted_at FROM orders WHERE id = ?', (order_row_id,)).fetchone()
        if row is None:
            raise ValueError(f"no order with id {order_row_id}")
        keys = ("id", "strategy", "symbol", "side", "requested_qty", "status", "filled_qty", "broker_order_id",
                "client_order_id", "submitted_at")
        order = dict(zip(keys, row))
        if not is_open_status(order["status"]):
            raise ValueError(f"order {order_row_id} is already terminal ({order['status']}); nothing to release")
        dispute = _open_dispute(conn, order_row_id)
        if str(order["status"]).lower() == DISPUTED_STATUS or dispute is not None:
            # Owner policy P-8: matching quantities do not settle a disputed fill: its
            # price or booked cost may still be wrong. Only the audited resolution can.
            raise ValueError(f"order {order_row_id} has an open fill dispute"
                             f"{f' (#{dispute[0]}: {dispute[1]})' if dispute else ''}; a release cannot clear it. "
                             "Check the broker's fills, then use `python -m tools.reconcile_order resolve` "
                             "(docs/DEPLOYMENT.md, 'Resolving a disputed fill').")
        booked = float(order["filled_qty"] or 0.0)
        if abs(booked - seen) > 1e-9 * max(1.0, booked):
            raise ValueError(f"order {order_row_id}: broker shows {seen} filled but {booked} is booked locally; "
                             "releasing would lose the difference. Let the engine reconcile it once the broker "
                             "answers, or resolve the position with tools/reconcile_position.py afterwards.")
        conn.execute("UPDATE orders SET status = 'released_manual', updated_at = ? WHERE id = ?",
                     (utc_now_iso(), order_row_id))
    return order


def open_orders(strategy, symbol=None, db_path=None):
    """Orders this strategy submitted that are not yet in a terminal state."""
    placeholders = ",".join("?" for _ in TERMINAL_ORDER_STATUSES)
    cols = ('id, symbol, side, requested_qty, broker_order_id, status, filled_qty, client_order_id, submitted_at, '
            'filled_avg_price, signal_price')
    open_clause = f'LOWER(status) NOT IN ({placeholders})'
    with db_connection(db_path) as conn:
        if symbol is None:
            rows = conn.execute(f'SELECT {cols} FROM orders WHERE strategy = ? AND {open_clause}',
                                (strategy, *TERMINAL_ORDER_STATUSES)).fetchall()
        else:
            rows = conn.execute(f'SELECT {cols} FROM orders WHERE strategy = ? AND symbol = ? AND {open_clause}',
                                (strategy, symbol, *TERMINAL_ORDER_STATUSES)).fetchall()
    return [{"id": r[0], "symbol": r[1], "side": r[2], "requested_qty": r[3], "broker_order_id": r[4],
             "status": r[5], "filled_qty": r[6], "client_order_id": r[7], "submitted_at": r[8],
             "filled_avg_price": r[9], "signal_price": r[10]} for r in rows]


def record_equity_snapshot(strategy, equity, cash_budget, positions_value, peak_equity, drawdown, risk_level, db_path=None):
    # A suspect reading has no drawdown; SQLite stores NaN as NULL, so pass None explicitly.
    if drawdown is None or drawdown != drawdown:
        drawdown = None
    with db_connection(db_path) as conn:
        conn.execute('''INSERT INTO equity_snapshots (timestamp, strategy, equity, cash_budget, positions_value, peak_equity, drawdown, risk_level)
                        VALUES (?,?,?,?,?,?,?,?)''',
                     (utc_now_iso(), strategy, equity, cash_budget, positions_value, peak_equity, drawdown, risk_level))
