"""
Broker execution adapter with fill reconciliation and strategy ownership.

This is the ONLY module that should submit or close orders. It guarantees:

  * a strategy can only sell what its own ledger says it owns, and never more
    than the shared account holds after every OTHER strategy's claim is
    honoured (no shorting, no liquidating another strategy's inventory),
                                                       -> audit C-02, S-03
  * UNKNOWN broker state is never treated as zero inventory: a sell or a
    write-off happens only after an authoritative position lookup; a timeout,
    5xx, rate limit or transport error refuses the action for this cycle,
                                                       -> third pass T-03
  * a new order is refused while this strategy already has an open order for
    the symbol (no duplicate exposure from repeated signals or restarts),
                                                       -> audit H-06
  * every order carries a client_order_id written to the database BEFORE it
    is sent, so an order whose broker id was never recorded is recovered by
    client id instead of being forgotten,              -> second pass S-01
  * fills, partial fills and rejections are read back from the broker and
    applied to the ledger in the same transaction that records them on the
    order row,                                         -> audit H-03/H-06, S-05
  * inventory missing at the broker is FLAGGED, never written off
    automatically: the ledger, cost and ownership are preserved and a human
    reconciles it (tools/reconcile_position.py -> portfolio.write_off, which
    is journaled separately from fills and can never increase equity);
    unsellable dust is left alone,          -> remediation R-1 (owner decision D1-B), T-01
  * every quantity is a share/coin quantity; dollars are converted exactly
    once, in the strategy's sizing step.

The `api` argument is an alpaca_trade_api.REST-like object; tests use
tests/fakes.py::FakeAlpaca.
"""
import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from core import portfolio
from core.config import ORDER_FILL_TIMEOUT_SECONDS
from core.logger import log_trade
from core.ratelimit import ShutdownRequested
from core.resilience import classify_exception, short_error

# Single source of truth for final order states (remediation R-4): everything
# else, including broker states this code has never seen, is treated as open.
TERMINAL_STATUSES = set(portfolio.TERMINAL_ORDER_STATUSES)
# An order the broker never acknowledged (no broker id) is only declared
# unknown_at_broker once a not-found answer persists past this grace period;
# right after an ambiguous submission a lookup can miss an order in flight.
UNKNOWN_ORDER_GRACE_MINUTES = 10
MIN_SELL_NOTIONAL = 1.0          # Alpaca will not accept a fractional order below $1
# Fourth pass F-07: there is no longer an age after which an order we cannot
# refresh stops blocking. The old 48 h release ("unresolved_stale") freed the
# symbol AND the order's budget reservation purely because lookups kept failing
# (a long outage), so a fill the broker made meanwhile could be forgotten and
# its cash committed twice. Such an order is alerted (UNRESOLVED_ORDER_ALERT_SECONDS)
# and released only by a human (tools/reconcile_order.py). Existing database
# rows already marked "unresolved_stale" stay terminal.
UNRESOLVED_ORDER_ALERT_SECONDS = 3600
ALPACA_POSITION_NOT_FOUND_CODE = 40410000
ALPACA_NOT_FOUND_CODE = 40410000          # Alpaca uses the same code for "order not found"
INCONSISTENT_FILL = portfolio.DISPUTED_STATUS   # "inconsistent_fill": a disputed fill (F-11, R2, policy P-8)
# Local open statuses meaning "this order's broker outcome, or its cash effect,
# is not established". They are persisted on the order row, so they survive a
# restart. While any order of a strategy is in one of them, that strategy opens
# no new entry, on any symbol (policy P-1, F-06; independent review R1).
# Exits are never blocked by this.
UNVERIFIED_LOCAL_STATUSES = ("submitting", "unresolved", "awaiting_fill_price", INCONSISTENT_FILL)


def to_broker_symbol(symbol):
    """Polygon crypto tickers are 'X:BTCUSD'; Alpaca stores 'BTCUSD'."""
    return symbol[2:] if symbol.startswith("X:") else symbol


@dataclass
class OrderResult:
    strategy: str
    symbol: str
    side: str
    requested_qty: float
    status: str
    order_id: Optional[str] = None
    filled_qty: float = 0.0
    filled_avg_price: Optional[float] = None
    realized_pnl: Optional[float] = None
    message: str = ""
    extras: dict = field(default_factory=dict)

    @property
    def filled(self):
        return self.filled_qty > 0


def _attr(obj, name, default=None):
    v = getattr(obj, name, None)
    if v is None and hasattr(obj, "_raw"):
        v = obj._raw.get(name, default)
    return default if v is None else v


def _finite_or_none(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _order_fill_state(order):
    """
    (status, cumulative filled qty, cumulative average fill price) from a
    broker order. Fourth pass F-11: values are validated, never trusted:
      * filled qty that is not a finite number >= 0 -> None ("unreadable":
        nothing may be booked from this response);
      * a price that is not a finite number > 0 -> None ("no price yet").
    float("nan") used to pass `if not fp` (NaN is truthy) and reach the ledger.
    Review R2: a filled quantity that is ABSENT (missing, None or "") is
    unreadable too. It used to read as 0, so a "filled" report without a
    quantity closed the order and released its budget reservation.
    """
    status = str(_attr(order, "status", "unknown")).lower()
    raw_q = _attr(order, "filled_qty", None)
    fq = None if raw_q in (None, "") else _finite_or_none(raw_q)
    if fq is not None and fq < 0:
        fq = None
    fp = _finite_or_none(_attr(order, "filled_avg_price", None))
    if fp is not None and fp <= 0:
        fp = None
    return status, fq, fp


def _fill_contradiction(status, fq, requested_qty):
    """
    Why a broker fill report cannot be trusted, or None (review R2). Nothing is
    booked from such a report: the order stays open as INCONSISTENT_FILL, keeps
    its budget reservation and blocks new entries until a consistent report
    arrives or a human resolves it. A legitimate unfilled cancellation
    ("canceled" / "expired" / "rejected" with a readable 0) and a partial fill
    ("partially_filled", or "canceled" / "expired" with part filled) are NOT
    contradictions. The rules are portfolio.fill_report_problem, the same ones
    the manual resolution applies (owner policy P-8, follow-up): "filled" means
    the whole requested quantity, and "rejected" means nothing filled.
    """
    problem = portfolio.fill_report_problem(status, fq, requested_qty)
    return None if problem is None else problem[1]


def _cas(o):
    """Compare-and-set expectation for a write computed from order row `o` (review R3)."""
    return dict(expected_status=o.get("status"), expected_filled_qty=float(o.get("filled_qty") or 0.0))


def _superseded(o, db_path):
    """
    A write computed from row `o` was refused because the row changed meanwhile
    (another reconciliation, a restart, a human) or is already terminal. The
    row is left as it is; its current state is returned, and the next
    reconciliation works from that (review R3).
    """
    cur = portfolio.order_state(o["id"], db_path=db_path)
    if cur is None:
        return "unresolved", float(o.get("filled_qty") or 0.0), None
    print(f"[execution] order {o['id']} {o.get('symbol')}: changed while it was being reconciled (now {cur[0]}, "
          f"{cur[1]} filled); this report was not applied")
    return cur


def _evidence(border, detail=None, source="broker_report"):
    """What the broker said, for the dispute record (owner policy P-8); raw values kept in the detail."""
    if border is None:
        return dict(source=source, detail=detail)
    status, fq, fp = _order_fill_state(border)
    raw = f"raw filled_qty={_attr(border, 'filled_qty', None)!r}, filled_avg_price={_attr(border, 'filled_avg_price', None)!r}"
    return dict(source=source, broker_status=status, broker_qty=fq, broker_avg=fp,
                detail=f"{detail}; {raw}" if detail else raw)


def _quarantine(strategy, o, broker_id, why, db_path, border=None, evidence=None):
    """
    Keeps order row `o` open as INCONSISTENT_FILL with an open dispute (owner
    policy P-8): nothing booked, reservation kept, entries blocked (R1). The
    first time, the dispute is opened with this report as its original
    evidence, logged and journaled; afterwards each new observation is
    appended to the dispute (repeats are counted, not repeated).
    """
    done = portfolio.mark_disputed(o["id"], why, evidence or _evidence(border, why), broker_order_id=broker_id,
                                   db_path=db_path, **_cas(o))
    if done is None:
        return _superseded(o, db_path)
    if done["opened"]:
        print(f"[execution] {strategy} order {o['id']} {o['symbol']}: {why}; nothing booked, order kept open "
              f"as {INCONSISTENT_FILL} (fill dispute #{done['dispute_id']}) for reconciliation")
        log_trade(strategy, o["symbol"], "RECONCILE", 0, o.get("requested_qty") or 0, pnl=None,
                  order_id=broker_id, status=INCONSISTENT_FILL, reason=f"fill dispute #{done['dispute_id']}: {why}",
                  db_path=db_path)
    elif done["new_evidence"]:
        print(f"[execution] {strategy} order {o['id']} {o['symbol']}: fill dispute #{done['dispute_id']} still open: "
              f"{why}")
    return INCONSISTENT_FILL, float(o.get("filled_qty") or 0.0), _finite_or_none(o.get("filled_avg_price"))


def _dispute_resolved(strategy, o, broker_id, how, db_path):
    print(f"[execution] {strategy} order {o['id']} {o['symbol']}: fill dispute resolved: {how}")
    log_trade(strategy, o["symbol"], "RECONCILE", 0, o.get("requested_qty") or 0, pnl=None, order_id=broker_id,
              status="dispute_resolved", reason=f"fill dispute resolved automatically: {how}", db_path=db_path)


def _exc_status_code(exc):
    """HTTP status of a broker exception, or None. alpaca_trade_api.APIError.status_code
    is a property that returns None unless an HTTP response is attached; raw
    requests.HTTPError carries it on .response."""
    for getter in (lambda e: e.status_code, lambda e: e.response.status_code):
        try:
            code = getter(exc)
        except Exception:
            continue
        if isinstance(code, int):
            return code
    return None


def _exc_alpaca_code(exc):
    try:
        code = exc.code
    except Exception:
        return None
    return code if isinstance(code, int) else None


def _is_definitive_rejection(exc):
    """
    True only when the broker AUTHORITATIVELY refused a submission (remediation
    R-4): an HTTP 4xx (or Alpaca 8-digit 4xx code) other than 408 timeout,
    409 conflict (e.g. the client order id already exists) and 429 rate limit.
    Timeouts, connection errors, 5xx and unreadable errors are ambiguous: the
    broker may have accepted the order.
    """
    code = _exc_status_code(exc)
    if code is None:
        ac = _exc_alpaca_code(exc)
        if ac is not None and 10_000_000 <= ac < 100_000_000:
            code = ac // 100_000
    return code is not None and 400 <= code < 500 and code not in (408, 409, 429)


def _is_not_found(exc):
    """
    AUTHORITATIVE "the broker has no such order" only (fourth pass F-07).
    Alpaca answers an unknown order with HTTP 404 and JSON code 40410000
    "order not found". A bare 404 (proxy, captive portal, wrong route: the
    text "404 Client Error: Not Found for url") used to count, which closed a
    possibly-filled order as unknown_at_broker. Now only Alpaca's code or an
    explicit "order not found" / "order does not exist" message counts;
    everything else is unknown state and the order stays open.
    """
    if _exc_alpaca_code(exc) == ALPACA_NOT_FOUND_CODE:
        return True
    text = str(exc).lower()
    return "order not found" in text or "order does not exist" in text


def _is_position_not_found(exc):
    """
    AUTHORITATIVE 'no such position' only (third pass T-03, tightened in
    remediation R-1). Alpaca answers a missing position with HTTP 404 and JSON
    code 40410000 'position does not exist'. Only that code or that message
    counts. A bare 404 (wrong base URL or route, symbol-format drift, a proxy)
    is NOT proof the position is gone, because "absent" now drives ledger
    flags and risk valuation. Anything else (timeout, 5xx, 429, connection or
    auth errors) is unknown state and must not be read as zero.
    """
    if _exc_alpaca_code(exc) == ALPACA_POSITION_NOT_FOUND_CODE:
        return True
    return "position does not exist" in str(exc).lower()


def broker_position_qty(api, broker_symbol):
    """
    Returns (qty, authoritative). authoritative=True with qty 0.0 means the
    broker positively reported no position; authoritative=False means the
    broker state is UNKNOWN (transient failure) and callers must fail closed.
    """
    try:
        pos = api.get_position(broker_symbol)
    except Exception as e:
        if _is_position_not_found(e):
            return 0.0, True
        print(f"[execution] broker position lookup for {broker_symbol} failed (unknown state): {e}")
        return None, False
    qty = _finite_or_none(getattr(pos, "qty", None))
    if qty is None:
        # Review R2: NaN or infinity is not a quantity. It used to be "authoritative".
        print(f"[execution] broker position for {broker_symbol} unreadable ({getattr(pos, 'qty', None)!r}); "
              "treated as unknown")
        return None, False
    return qty, True


@dataclass
class BrokerQuote:
    """
    What the broker says about one account position.
    status: "ok"      -> position exists; qty and (usually) price are set
            "absent"  -> broker AUTHORITATIVELY reports no position
            "unknown" -> transient failure; nothing may be inferred
    """
    status: str
    qty: Optional[float] = None
    price: Optional[float] = None


def broker_quote(api, broker_symbol):
    """One position lookup, classified as ok / absent / unknown (remediation R-1)."""
    try:
        pos = api.get_position(broker_symbol)
    except Exception as e:
        if _is_position_not_found(e):
            return BrokerQuote("absent", 0.0, None)
        print(f"[execution] broker position lookup for {broker_symbol} failed (unknown state): {e}")
        return BrokerQuote("unknown")
    qty = _finite_or_none(getattr(pos, "qty", None))
    if qty is None:
        print(f"[execution] broker position for {broker_symbol} unreadable ({getattr(pos, 'qty', None)!r}); "
              "treated as unknown")
        return BrokerQuote("unknown")
    price = None
    try:
        price = float(pos.current_price)
        if not (math.isfinite(price) and price > 0):
            price = None
    except Exception:
        price = None
    return BrokerQuote("ok", qty, price)


def _age_hours(iso_ts):
    try:
        dt = datetime.fromisoformat(iso_ts)
    except (TypeError, ValueError):
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0


def wait_for_fill(api, order_id, timeout=ORDER_FILL_TIMEOUT_SECONDS, poll=1.0,
                  sleep_fn=time.sleep, clock_fn=time.monotonic):
    """Polls the broker until the order is terminal or the timeout passes."""
    start = clock_fn()
    order = api.get_order(order_id)
    while True:
        status, _, _ = _order_fill_state(order)
        if status in TERMINAL_STATUSES:
            return order
        if clock_fn() - start >= timeout:
            return order
        sleep_fn(poll)
        order = api.get_order(order_id)


def _fetch_broker_order(api, o):
    """Looks an order up by broker id, falling back to client id. Returns (order, error)."""
    if o.get("broker_order_id"):
        try:
            return api.get_order(o["broker_order_id"]), None
        except Exception as e:
            if not _is_not_found(e):
                return None, e
            # fall through to client id lookup: the broker id may have been mis-recorded
    if o.get("client_order_id"):
        try:
            return api.get_order_by_client_order_id(o["client_order_id"]), None
        except Exception as e:
            return None, e
    return None, LookupError("no broker id and no client id")


def _incremental_fill_price(already, prev_avg, cum_qty, cum_avg):
    """
    Price of the NEW quantity in a cumulative broker fill report (F-11).
    Brokers report the CUMULATIVE filled quantity and the average price of
    everything filled so far. The ledger already booked `already` at
    `prev_avg`, so the new (cum_qty - already) shares cost
        cum_qty * cum_avg - already * prev_avg.
    Booking the delta at the cumulative average (the old code) misstated the
    cost: 2 @ 100 then 3 @ 110 (cumulative 5 @ 106) booked 518 instead of 530.
    Returns None when the reports contradict each other (non-positive or
    non-finite implied price): nothing is booked from such data.
    """
    delta = cum_qty - already
    if delta <= 0:
        return None
    if already <= 1e-12 or prev_avg is None or not (prev_avg > 0):
        return cum_avg
    price = (cum_qty * cum_avg - already * prev_avg) / delta
    return price if math.isfinite(price) and price > 0 else None


# A report whose average differs from the booked one by more than this (relative)
# is a price revision, not rounding (review R3).
PRICE_REVISION_TOLERANCE = 1e-6
_REVISIONS_NOTED = set()


def _apply_order_state(strategy, o, border, db_path):
    """
    Applies any unapplied fill from `border` to the ledger + order row atomically.
    Idempotent: the same broker response applied twice (a duplicate
    reconciliation, a second process) books nothing the second time, because
    the ledger update is conditional on the order row still holding the
    filled quantity this call read (portfolio.apply_fill expected_filled_qty).

    Review R3:
      * every write is a compare-and-set on the row this call read (`o`),
        status AND filled quantity, and a terminal row is never reopened. A
        stale snapshot (read before another reconciliation closed the order)
        used to set a filled order back to "new";
      * the stored average is always the average of what was BOOKED; only a
        booking (apply_fill) changes it. A report that revised the average
        without adding quantity used to overwrite it, and the next increment
        was then priced against an average that was never booked
        (2 @ 100, a revision to 101, then 5 @ 106 booked 528 instead of 530).
        A revision while the order is still working is noted and left to the
        next cumulative report, which prices the new shares against what was
        booked, so the order's total stays exact. A revision in a FINAL report
        cannot be absorbed: the order is kept open as INCONSISTENT_FILL.
    """
    status, fq, fp = _order_fill_state(border)
    broker_id = str(_attr(border, "id", "") or "") or o.get("broker_order_id")
    disputed = str(o.get("status") or "").lower() == INCONSISTENT_FILL
    why = _fill_contradiction(status, fq, o.get("requested_qty"))
    if why:
        return _quarantine(strategy, o, broker_id, why, db_path, border)
    already = float(o.get("filled_qty") or 0.0)
    prev_avg = _finite_or_none(o.get("filled_avg_price"))
    delta = fq - already
    tol = 1e-9 * max(1.0, fq)
    if delta > tol:
        if not fp and disputed:
            return _quarantine(strategy, o, broker_id, f"report adds {delta} filled without a price", db_path, border)
        if not fp:
            # Filled quantity without a price cannot be booked. Keep the order in an
            # OPEN local state ("awaiting_fill_price") so the next reconcile retries;
            # writing the broker's terminal status here would lose the fill forever.
            if not portfolio.update_order(o["id"], "awaiting_fill_price", broker_order_id=broker_id,
                                          db_path=db_path, **_cas(o)):
                return _superseded(o, db_path)
            return "awaiting_fill_price", already, fp
        price = _incremental_fill_price(already, prev_avg, fq, fp)
        if price is None:
            return _quarantine(strategy, o, broker_id, f"cumulative fill {fq} @ {fp} contradicts the {already} @ "
                                                       f"{prev_avg} already booked", db_path, border)
        try:
            portfolio.apply_fill(strategy, o["symbol"], o["side"], delta, price, db_path=db_path,
                                 order_update=(o["id"], status, fq, fp), broker_order_id=broker_id,
                                 reason="reconciled broker fill", **_cas(o))
        except portfolio.FillAlreadyApplied:
            return _superseded(o, db_path)
        except ValueError as e:
            # A sell fill larger than the ledger (another strategy's shares, or a wrong
            # ledger). Review R2: this used to close the order as "reconcile_error",
            # showing the shares as filled although nothing was booked, and released
            # it. It now stays open and unverified until a human resolves it (P-8).
            return _quarantine(strategy, o, broker_id, f"broker fill could not be booked: {e}", db_path, border)
        if disputed and not portfolio.is_final_fill_status(status):
            # Booked, but a non-final report cannot end the dispute (P-8 follow-up):
            # apply_fill kept the row disputed and added the report to the evidence.
            print(f"[execution] {strategy} order {o['id']} {o['symbol']}: booked {delta} more from a {status} report; "
                  "fill dispute stays open until a final report confirms the order")
            return INCONSISTENT_FILL, fq, fp
        if disputed:
            # apply_fill closed the dispute in the same transaction (P-8).
            _dispute_resolved(strategy, o, broker_id, f"broker reports {status} {fq} @ {fp}; booked {delta} more, "
                                                       "so the booked total now equals the broker's", db_path)
        return status, fq, fp
    if delta < -tol:
        # The broker now reports LESS than was already booked: an out-of-order or
        # stale response. Never un-book a fill from it. A non-terminal report is
        # ignored (a newer one will come); a terminal one contradicts the ledger and
        # keeps the order open for a human instead of closing it on bad data.
        if status in TERMINAL_STATUSES or disputed:
            return _quarantine(strategy, o, broker_id, f"broker reports {status} with {fq} filled but {already} "
                                                       "is booked", db_path, border)
        return o.get("status") or status, already, prev_avg
    # No new quantity.
    if disputed:
        # Owner policy P-8: the dispute ends only on evidence that establishes the
        # booked accounting: a FINAL broker status (follow-up: a stale working
        # snapshot or an unrecognised status can repeat the old figures and proves
        # nothing), a quantity consistent with the order (checked above), the same
        # quantity as booked AND, when anything is booked, the same average price.
        # A report without a price cannot confirm the cost.
        if not portfolio.is_final_fill_status(status):
            return _quarantine(strategy, o, broker_id, f"broker reports {status} with {fq} filled, which is not a "
                                                       "final report; a dispute ends only on a final report",
                               db_path, border)
        if already <= tol:
            agrees = True
        elif fp is None or prev_avg is None:
            agrees = False
            why = f"broker reports {status} {fq} with no average price; the booked cost ({already} @ {prev_avg}) " \
                  "cannot be confirmed"
        else:
            agrees = abs(fp - prev_avg) <= PRICE_REVISION_TOLERANCE * prev_avg
            why = f"broker reports {status} {fq} @ {fp}; booked {already} @ {prev_avg}"
        if not agrees:
            return _quarantine(strategy, o, broker_id, why, db_path, border)
        did = portfolio.resolve_dispute_consistent(o["id"], status, _evidence(border, "report agrees with the booked fill"),
                                                   broker_order_id=broker_id, expected_filled_qty=already,
                                                   db_path=db_path)
        if did is None:
            return _superseded(o, db_path)
        _dispute_resolved(strategy, o, broker_id, f"broker reports {status} {fq} @ {fp}, as booked", db_path)
        return status, fq, prev_avg
    if already > tol and fp is not None and prev_avg is not None and \
            abs(fp - prev_avg) > PRICE_REVISION_TOLERANCE * prev_avg:
        if status in TERMINAL_STATUSES:
            return _quarantine(strategy, o, broker_id, f"final report revises the average of the {already} booked "
                                                       f"shares from {prev_avg} to {fp}", db_path, border)
        if (o["id"], fp) not in _REVISIONS_NOTED:
            _REVISIONS_NOTED.add((o["id"], fp))
            print(f"[execution] {strategy} order {o['id']} {o['symbol']}: broker revised the average of the {already} "
                  f"booked shares from {prev_avg} to {fp} with no new quantity; booked average kept, the next "
                  "cumulative report settles the order's total")
    if not portfolio.update_order(o["id"], status, broker_order_id=broker_id, db_path=db_path, **_cas(o)):
        return _superseded(o, db_path)
    return status, fq, prev_avg


# (strategy, db_path) -> position in the open-order list where the next pass starts (review R4)
_RECONCILE_START = {}


def reconcile_open_orders(api, strategy, db_path=None, report=None):
    """
    Refreshes every locally-open order from the broker and applies any fill
    quantity not yet applied to the ledger. Called at startup (fills that
    happened while the process was down) and before each new order.
    Returns the list of orders that are still open. Never raises for broker errors.

    `report` (optional dict) receives, for the entry gate (fourth pass F-06):
      * "unverified": ids of open orders whose broker state could not be
        established this time (lookup failed, never acknowledged yet, still
        "submitting"). While any exist the strategy opens no new entry;
      * "stale": those orders unverified for longer than
        UNRESOLVED_ORDER_ALERT_SECONDS (alerted; NEVER released by age).
      * "deferred": ids not looked up in this pass (see below).

    Review R4: a pass is bounded. When a lookup fails because the broker is
    unreachable or rate-limiting (or a shutdown was requested), the remaining
    orders are NOT queried in this pass: each further lookup would only wait
    out the same cooldown (seven orders under a 300 s Retry-After kept the
    startup pass silent past the watchdog limit). They stay open and count as
    unverified, so entries stay blocked. The next pass starts with the order
    after the one that failed, so every order gets its turn (fair retry).
    """
    still_open = []
    unverified, stale, deferred = [], [], []
    orders = portfolio.open_orders(strategy, db_path=db_path)
    key = (strategy, db_path)
    start = _RECONCILE_START.get(key, 0) % len(orders) if orders else 0
    orders = orders[start:] + orders[:start]
    stop_at = None
    for i, o in enumerate(orders):
        if stop_at is not None:
            still_open.append(dict(o))
            unverified.append(o["id"])
            deferred.append(o["id"])
            continue
        border, err = _fetch_broker_order(api, o)
        if border is not None:
            pass
        elif isinstance(err, ShutdownRequested):
            stop_at = i                   # stopping: no state change, nothing more looked up
            still_open.append(dict(o))
            unverified.append(o["id"])
            continue
        elif not _is_not_found(err) and classify_exception(err) is not None:
            stop_at = i                   # broker unreachable or rate-limiting: defer the rest
        if border is None and str(o.get("status") or "").lower() == INCONSISTENT_FILL:
            # Owner policy P-8: neither a not-found answer nor a failed lookup settles
            # a disputed fill. The order stays disputed and blocking; the observation
            # is added to the dispute's evidence (repeats are only counted).
            source = "not_found" if err is not None and _is_not_found(err) else "lookup_failed"
            detail = short_error(err) if err is not None else "no broker or client order id to look up"
            _quarantine(strategy, o, o.get("broker_order_id"),
                        "broker has no record of the order" if source == "not_found"
                        else f"broker lookup failed: {detail}",
                        db_path, evidence=dict(source=source, detail=detail))
            still_open.append(dict(o))
            unverified.append(o["id"])
            if _age_hours(o.get("submitted_at")) * 3600 >= UNRESOLVED_ORDER_ALERT_SECONDS:
                stale.append(o)
            continue
        if border is None:
            if err is not None and _is_not_found(err):
                if not o.get("broker_order_id") and _age_hours(o.get("submitted_at")) * 60 < UNKNOWN_ORDER_GRACE_MINUTES:
                    # Never acknowledged and only just submitted: a miss is not yet proof (R-4).
                    still_open.append({**o, "status": "unresolved"})
                    unverified.append(o["id"])
                    portfolio.update_order(o["id"], "unresolved", db_path=db_path, **_cas(o))
                    print(f"[execution] {strategy} order {o['id']} not found yet; keeping it open (grace period)")
                    continue
                # The broker AUTHORITATIVELY has no record of it (e.g. paper account reset): it cannot fill.
                if not portfolio.update_order(o["id"], "unknown_at_broker", db_path=db_path, **_cas(o)):
                    status = _superseded(o, db_path)[0]
                    if status not in TERMINAL_STATUSES:
                        still_open.append({**o, "status": status})
                        unverified.append(o["id"])
                    continue
                print(f"[execution] {strategy} order {o['id']} unknown at broker; closed it locally")
                log_trade(strategy, o["symbol"], "RECONCILE", 0, o["requested_qty"], pnl=None,
                          status="unknown_at_broker", reason=f"broker has no record of order: {err}", db_path=db_path)
                continue
            still_open.append({**o, "status": "unresolved"})
            unverified.append(o["id"])
            if _age_hours(o.get("submitted_at")) * 3600 >= UNRESOLVED_ORDER_ALERT_SECONDS:
                stale.append(o)
            if o.get("status") != "unresolved" and portfolio.update_order(o["id"], "unresolved", db_path=db_path,
                                                                          **_cas(o)):
                print(f"[execution] {strategy} could not refresh order {o['id']}: {err}")
            continue
        status, fq, fp = _apply_order_state(strategy, o, border, db_path)
        if status not in TERMINAL_STATUSES:
            still_open.append({**o, "status": status, "filled_qty": fq})
            # Broker answered, but its numbers cannot be booked (no price yet,
            # unreadable or self-contradictory): the cash effect is unknown, so the
            # entry gate treats the order as unverified too.
            if status in UNVERIFIED_LOCAL_STATUSES or _order_fill_state(border)[1] is None:
                unverified.append(o["id"])
                if _age_hours(o.get("submitted_at")) * 3600 >= UNRESOLVED_ORDER_ALERT_SECONDS:
                    stale.append({**o, "status": status, "filled_qty": fq})
    if stop_at is not None and orders:
        _RECONCILE_START[key] = (start + stop_at + 1) % len(orders)
        if deferred:
            print(f"[execution] {strategy}: broker unavailable during order reconciliation; {len(deferred)} "
                  "order(s) deferred to the next pass")
    if report is not None:
        report["unverified"] = unverified
        report["stale"] = stale
        report["deferred"] = deferred
    return still_open


def has_open_order(api, strategy, symbol, db_path=None):
    return any(o["symbol"] == symbol for o in reconcile_open_orders(api, strategy, db_path=db_path))


def unverified_orders(strategy, db_path=None):
    """
    Open orders of `strategy` whose broker outcome is not established, read
    from the order rows (so the answer survives a restart). Used to stop new
    entries the moment an order's outcome becomes unknown (review R1).
    """
    return [o for o in portfolio.open_orders(strategy, db_path=db_path)
            if str(o.get("status") or "").lower() in UNVERIFIED_LOCAL_STATUSES]


def record_discrepancy(strategy, symbol, missing_qty, mark, reason, risk_state=None, owned_qty=None,
                       account_qty=None, others=None, db_path=None):
    """
    Flags `missing_qty` as not held at the broker (owner decision D1-B: no
    automatic write-off). When the flag is new or changed, a visible RECONCILE
    row with status "discrepancy_flagged" is written to `trades`; cash,
    quantity, cost and ownership are untouched. Returns True if it changed.
    """
    detail = f"{reason}; ledger {owned_qty}, account {account_qty}, claimed by others {others}"
    changed = portfolio.flag_discrepancy(strategy, symbol, missing_qty, detail, db_path=db_path)
    if changed:
        print(f"[execution] DISCREPANCY {strategy} {symbol}: {missing_qty} flagged for manual reconciliation ({detail})")
        log_trade(strategy, symbol, "RECONCILE", mark or 0.0, missing_qty, pnl=None, reason=detail,
                  status="discrepancy_flagged", strategy_position_before=owned_qty,
                  account_position_before=account_qty, risk_state=risk_state, db_path=db_path)
    return changed


def manual_write_off(strategy, symbol, mark, operator_note, db_path=None):
    """
    HUMAN-INITIATED resolution of a flagged discrepancy (tools/reconcile_position.py).
    Writes off exactly the flagged quantity through portfolio.write_off (cash
    credited at min(mark, cost); never a gain), journaled as WRITE_OFF_DRIFT,
    plus a RECONCILE row with status "written_off". Never called by the engine.
    """
    missing = portfolio.get_discrepancy_qty(strategy, symbol, db_path=db_path)
    if missing <= 0:
        raise ValueError(f"{strategy} {symbol} has no flagged discrepancy to write off")
    owned_qty = portfolio.get_position_qty(strategy, symbol, db_path=db_path)
    reason = f"manual write-off of flagged discrepancy: {operator_note}"
    credited, realized = portfolio.write_off(strategy, symbol, missing, mark, reason, db_path=db_path)
    log_trade(strategy, symbol, "RECONCILE", mark or 0.0, missing, pnl=realized if realized else None, reason=reason,
              status="written_off", strategy_position_before=owned_qty, db_path=db_path)
    return credited, realized


def submit_and_track(api, strategy, symbol, side, qty, signal_price, reason,
                     time_in_force="day", risk_state=None, model_output=None,
                     wait=True, db_path=None, sleep_fn=time.sleep, clock_fn=time.monotonic):
    """
    Submits a market order for `qty` shares/coins, waits for the fill, updates
    the strategy ledger and writes ONE trades row with the real outcome.
    Never raises for a broker rejection: returns an OrderResult with status.
    """
    side = side.lower()
    broker_symbol = to_broker_symbol(symbol)
    try:
        qty = float(qty)
    except (TypeError, ValueError):
        qty = float("nan")
    if not math.isfinite(qty) or qty <= 0:
        return OrderResult(strategy, symbol, side, qty, "refused", message="quantity must be a positive finite number")

    owned_qty, avg_entry, _ = portfolio.get_position(strategy, symbol, db_path=db_path)
    if side == "sell":
        if owned_qty <= 0:
            return OrderResult(strategy, symbol, side, qty, "refused",
                               message=f"{strategy} owns no {symbol}; refusing to sell (no shorting)")
        if qty > owned_qty * (1 + 1e-6):
            print(f"[execution] {strategy} asked to sell {qty} {symbol} but owns {owned_qty}; clamping")
            qty = owned_qty
    elif side != "buy":
        return OrderResult(strategy, symbol, side, qty, "refused", message=f"unknown side {side}")

    refresh = {}
    still_open = reconcile_open_orders(api, strategy, db_path=db_path, report=refresh)
    # Owner policy P-8: a disputed BUY that can no longer fill at the broker does not
    # stop a sell of the shares the ledger holds (a protective exit). Re-checked
    # inside the reservation transaction (portfolio.reserve_sell_order).
    exempt = portfolio.exit_exempt_order_ids(strategy, symbol, db_path=db_path) if side == "sell" else set()
    if any(o["symbol"] == symbol and o["id"] not in exempt for o in still_open):
        return OrderResult(strategy, symbol, side, qty, "refused",
                           message=f"{strategy} already has an open {symbol} order; not submitting another")
    if side == "buy":
        # Review R1: an order whose outcome is unknown (lost acknowledgement, failed
        # lookup, unbookable fill) may already have spent this strategy's cash or
        # changed its exposure. No new entry, on ANY symbol, until it is reconciled.
        # Exits are not affected.
        pending = unverified_orders(strategy, db_path)
        if refresh.get("unverified") or pending:
            names = sorted({o["symbol"] for o in pending}) or refresh.get("unverified")
            return OrderResult(strategy, symbol, side, qty, "refused",
                               message=f"{strategy} has order(s) with an unknown broker outcome ({names}); "
                                       "no new entry until they are reconciled")

    account_qty_before, authoritative = broker_position_qty(api, broker_symbol)
    if side == "sell":
        if not authoritative:
            # Fail closed (third pass T-03): unknown broker state is not zero inventory.
            return OrderResult(strategy, symbol, side, qty, "refused",
                               message=f"broker position for {symbol} unknown (transient error); not selling this cycle")
        # The account is shared. Honour every OTHER strategy's (unflagged) ledger claim
        # first; this strategy may only sell what is left (second-pass S-03). Whatever this
        # strategy owns beyond that is not at the broker: it is FLAGGED for manual
        # reconciliation and left in the ledger (remediation R-1, owner decision D1-B).
        others = portfolio.total_ledger_qty(symbol, exclude_strategy=strategy, db_path=db_path)
        available = max(0.0, account_qty_before - others)
        if available + 1e-9 < qty:
            missing = owned_qty - available
            record_discrepancy(strategy, symbol, missing, signal_price or avg_entry,
                               "ledger quantity missing at broker", risk_state,
                               owned_qty, account_qty_before, others, db_path)
            qty = available
            if qty <= 0:
                return OrderResult(strategy, symbol, side, missing, "discrepancy",
                                   message=f"{symbol} not held at broker; {missing} flagged for manual "
                                           "reconciliation, ledger preserved")
        if qty * (signal_price or avg_entry) < MIN_SELL_NOTIONAL:
            # Below the broker minimum: unsellable dust. Leave it in the ledger (it is
            # still real inventory) and do nothing; never credit cash for shares that
            # were not sold (third pass T-01).
            return OrderResult(strategy, symbol, side, qty, "dust",
                               message=f"{qty} {symbol} is below the broker minimum notional; left in place")

    client_order_id = f"sq-{strategy}-{uuid.uuid4().hex[:20]}"
    if side == "buy":
        # Strict per-strategy budget (remediation R-3): the check and the reservation
        # (this order row) are one atomic transaction.
        try:
            row_id, available = portfolio.reserve_buy_order(strategy, symbol, qty, signal_price, reason=reason,
                                                            client_order_id=client_order_id, db_path=db_path,
                                                            exclusive_symbol=True,
                                                            blocking_statuses=UNVERIFIED_LOCAL_STATUSES)
        except portfolio.OrderConflict as e:
            # Review R6: the open-order and unknown-outcome checks above ran outside
            # this transaction; a second worker can pass them at the same moment.
            return OrderResult(strategy, symbol, side, qty, "refused", message=f"{e}; not submitting another")
        if row_id is None:
            return OrderResult(strategy, symbol, side, qty, "refused",
                               message=f"insufficient strategy budget: order ~${qty * (signal_price or 0):.2f} "
                                       f"exceeds available ${available:.2f}")
    else:
        try:
            row_id = portfolio.reserve_sell_order(strategy, symbol, qty, signal_price, reason=reason,
                                                  client_order_id=client_order_id, db_path=db_path)
        except portfolio.OrderConflict as e:
            return OrderResult(strategy, symbol, side, qty, "refused", message=f"{e}; not submitting")
    try:
        order = api.submit_order(symbol=broker_symbol, qty=qty, side=side, type="market",
                                 time_in_force=time_in_force, client_order_id=client_order_id)
    except Exception as e:
        # The broker may have accepted the order even though we saw an exception
        # (network timeout after processing). Check by client id first.
        order, lookup_err = None, None
        try:
            order = api.get_order_by_client_order_id(client_order_id)
        except Exception as le:
            lookup_err = le
        if order is None:
            if _is_definitive_rejection(e):
                portfolio.update_order(row_id, "rejected", db_path=db_path, expected_status="submitting")
                log_trade(strategy, symbol, side.upper(), signal_price, qty, pnl=None, reason=reason,
                          signal_price=signal_price, status="rejected", filled_qty=0.0,
                          strategy_position_before=owned_qty, account_position_before=account_qty_before,
                          risk_state=risk_state, model_output=model_output, db_path=db_path)
                return OrderResult(strategy, symbol, side, qty, "rejected", message=f"broker rejected: {e}")
            # Ambiguous (remediation R-4): no authoritative evidence the order failed. Keep
            # it OPEN so reconcile_open_orders looks it up by client id every cycle; it keeps
            # blocking a duplicate order for the symbol and keeps its budget reservation.
            portfolio.update_order(row_id, "unresolved", db_path=db_path, expected_status="submitting")
            log_trade(strategy, symbol, side.upper(), signal_price, qty, pnl=None, reason=reason,
                      signal_price=signal_price, status="unresolved", filled_qty=None,
                      strategy_position_before=owned_qty, account_position_before=account_qty_before,
                      risk_state=risk_state, model_output=model_output, db_path=db_path)
            print(f"[execution] {strategy} {side} {qty} {symbol}: submission outcome unknown ({e}; "
                  f"client-id lookup: {lookup_err}); kept open for reconciliation")
            return OrderResult(strategy, symbol, side, qty, "unresolved",
                               message=f"submission outcome unknown ({e}); will be reconciled by client id "
                                       f"{client_order_id}")
        print(f"[execution] submit raised ({e}) but the broker has the order; continuing with it")

    order_id = str(_attr(order, "id", ""))
    # Review R3: this row's own transitions are compare-and-set too. If another
    # reconciliation (a second worker, by client id) already moved it on, its
    # newer state is never overwritten; the later writes below then do nothing
    # and the next reconciliation continues from the stored row.
    if not portfolio.update_order(row_id, "new", broker_order_id=order_id, db_path=db_path,
                                  expected_status="submitting"):
        print(f"[execution] {strategy} {side} {symbol}: order row {row_id} was already updated by a "
              "reconciliation; leaving it to that")
    mine = dict(expected_status="new", expected_filled_qty=0.0)

    if wait:
        try:
            order = wait_for_fill(api, order_id, sleep_fn=sleep_fn, clock_fn=clock_fn)
        except Exception as e:
            print(f"[execution] could not poll order {order_id}: {e}")

    status, filled_qty, filled_avg_price = _order_fill_state(order)
    realized = None
    booked_qty = 0.0
    # Review R2: the same validation as the later reconciliation path. A missing or
    # non-finite quantity, "filled" with nothing filled, or more filled than ordered
    # books nothing (it was F-11's "unreadable" case only).
    why = _fill_contradiction(status, filled_qty, qty)
    if why is None and filled_qty > 0 and filled_avg_price:
        try:
            realized = portfolio.apply_fill(strategy, symbol, side, filled_qty, filled_avg_price, db_path=db_path,
                                            order_update=(row_id, status, filled_qty, filled_avg_price),
                                            broker_order_id=order_id, reason=reason, **mine)
            booked_qty = filled_qty
        except portfolio.FillAlreadyApplied:
            print(f"[execution] {strategy} {side} {symbol}: fill already booked by a concurrent reconciliation")
            realized = None
        except ValueError as e:              # e.g. a sell larger than the ledger after a concurrent change
            why = f"broker fill could not be booked: {e}"
        if side == "buy":
            realized = None
    elif why is None:
        # Nothing booked: keep filled_qty at 0 so a later reconcile books it when a price exists.
        # A fill without a price must stay OPEN locally ("awaiting_fill_price"), exactly as in
        # _apply_order_state; storing the broker's terminal "filled" here lost it (R-4).
        local_status = "awaiting_fill_price" if filled_qty > 0 else status
        portfolio.update_order(row_id, local_status, db_path=db_path, **mine)
    if why is not None:
        done = portfolio.mark_disputed(row_id, why, dict(source="broker_report", broker_status=status,
                                                         broker_qty=filled_qty, broker_avg=filled_avg_price,
                                                         detail=f"{why}; reply to the submission"),
                                       broker_order_id=order_id, db_path=db_path, **mine)
        tag = f" (fill dispute #{done['dispute_id']})" if done else ""
        print(f"[execution] {strategy} {side} {qty} {symbol}: {why}; nothing booked, order kept open as "
              f"{INCONSISTENT_FILL}{tag} for reconciliation")
        status, filled_qty = INCONSISTENT_FILL, 0.0

    log_trade(strategy, symbol, side.upper(), signal_price, qty, pnl=realized, reason=reason,
              signal_price=signal_price, order_id=order_id, status=status,
              filled_qty=booked_qty, filled_avg_price=filled_avg_price,
              strategy_position_before=owned_qty, account_position_before=account_qty_before,
              risk_state=risk_state, model_output=model_output, db_path=db_path)

    if why is not None:
        msg = f"{why}; nothing booked, kept open for reconciliation"
    elif filled_qty > 0 and booked_qty <= 0:
        status = "awaiting_fill_price"
        msg = "broker reports a fill without a price; it will be booked when reconciled"
    elif status == "rejected":
        msg = "broker rejected the order"
    elif status in TERMINAL_STATUSES and filled_qty <= 0:
        msg = f"order ended {status} with no fill"
    elif status not in TERMINAL_STATUSES:
        msg = f"order still {status}; will be reconciled next cycle"
    else:
        msg = "filled"
    return OrderResult(strategy, symbol, side, qty, status, order_id, booked_qty, filled_avg_price, realized, msg)


def close_strategy_position(api, strategy, symbol, signal_price, reason, time_in_force="day",
                            risk_state=None, model_output=None, db_path=None, **kw):
    """Sells exactly the quantity this strategy owns of `symbol`. Never account-wide."""
    owned_qty, _, _ = portfolio.get_position(strategy, symbol, db_path=db_path)
    if owned_qty <= 0:
        return OrderResult(strategy, symbol, "sell", 0.0, "refused", message="nothing owned")
    return submit_and_track(api, strategy, symbol, "sell", owned_qty, signal_price, reason,
                            time_in_force=time_in_force, risk_state=risk_state,
                            model_output=model_output, db_path=db_path, **kw)


def close_all_strategy_positions(api, strategy, mark_prices, reason, time_in_force="day",
                                 risk_state=None, db_path=None, **kw):
    """
    Emergency exit for ONE strategy: closes each position in its own ledger.
    Replaces api.close_all_positions(), which liquidated every strategy.
    A position whose whole quantity is flagged as missing at the broker has
    nothing to sell; it is reported as "discrepancy" without a broker call.
    """
    results = []
    flagged = {sym: d["missing_qty"] for (_, sym), d in portfolio.get_discrepancies(strategy, db_path=db_path).items()}
    for symbol, (qty, avg, _) in portfolio.list_positions(strategy, db_path=db_path).items():
        if qty - flagged.get(symbol, 0.0) <= 1e-9:
            results.append(OrderResult(strategy, symbol, "sell", qty, "discrepancy",
                                       message="entire position flagged as missing at broker; awaiting manual reconciliation"))
            continue
        px = mark_prices.get(symbol) or avg
        results.append(close_strategy_position(api, strategy, symbol, px, reason,
                                               time_in_force=time_in_force, risk_state=risk_state,
                                               db_path=db_path, **kw))
    return results
