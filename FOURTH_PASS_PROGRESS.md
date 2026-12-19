# Fourth-Pass Reliability Audit: Progress Log

Branch: `claude/cool-curie-rv9ccr`. Started from `c99c4d0` (`origin/acer-integration-fixes`,
"Ignore local venv in Docker source-file test"), verified identical tree, no extra commits.

This file is updated at each milestone. The findings themselves are in
`ENGINEERING_AUDIT.md` section 15. The evidence is in `FOURTH_PASS_VALIDATION.md`.

## Milestone 1: P0 outage resilience, reconciliation gate, partial fills

Baseline before any change: 310 passed, 0 skipped (Python 3.11.18, pinned requirements
without torch, because download.pytorch.org is not reachable from this environment).

Reproduced before fixing:

- **December 18 watchdog loop.** The pre-fix code fails 12 of the 16 new outage tests.
  - In the simulation of the Dec 18 timeline, the watchdog flags the thread hung at
    12:42:04 EST. The real log shows the first watchdog shutdown at 12:42:32 EST,
    28 seconds apart.
  - The crash-loop window (3600 s, counted by start time) can never hold three exits
    that are 30 minutes apart, so SAFE MODE was unreachable for this failure mode.
- **Partial-fill accounting.** 2 shares at 100, then 3 at 110 (cumulative 5 at 106):
  - the pre-fix code books $518.00 at a $103.60 average;
  - the true cost is $530.00 at $106.00.

Fixed in this milestone (finding IDs F-NN, see the audit):

- **F-01.** A broker or market-data outage is now DEGRADED, not a silent hang.
  - Heartbeats stay fresh, and the thread retries with bounded, jittered backoff
    (60–300 s).
  - Logs are throttled: the first failure in full, then a summary every 10 minutes.
  - Recovery is logged and alerted.
- **F-02.** An internal fault (programming error) is still detected by the watchdog.
  - Status becomes FAULT and the liveness heartbeat is not refreshed until a cycle
    completes again.
  - A genuinely hung thread writes nothing.
- **F-03.** The crash-loop window is now 6 h and counts exits by `ended_at`, so
  repeated 30-minute watchdog exits reach SAFE MODE and the restart budget.
- **F-04.** Alpaca requests now have connect and read timeouts. The SDK's own blocking
  retry loop is disabled.
- **F-05.** A shared rate limiter now exists per (provider, credential). It honours
  Retry-After and stops waiting on shutdown. It is wired into Alpaca; Polygon is next.
- **F-06.** Entries are now gated on reconciliation every cycle, not only at startup.
  - After any outage, failed order lookup or fault, new entries stay blocked until open
    orders and positions have been reconciled again.
  - Exits are never gated.
- **F-07.** An order whose state cannot be established is never released by age.
  - The 48 h auto-release is removed.
  - Stale orders are alerted, and release is manual.
  - A bare HTTP 404 is no longer treated as Alpaca's "order not found".
- **F-08.** If market data is down while the broker is up, a held position is still
  protected. The stop loss and kill switch run on the broker-validated quote.
- **F-10.** The kill switch now halts the strategy before it closes positions.
- **F-11.** Fills are booked correctly.
  - The incremental partial-fill price is now correct.
  - Bookings are idempotent: a compare-and-set on the order row's filled quantity
    makes them safe across threads and restarts.
  - NaN, inf, negative and unparseable broker numbers are never booked.
  - Contradictory cumulative reports leave the order open as `inconsistent_fill`.

Tests after milestone 1: **348 passed**, 0 skipped, 0 deselected. The 38 new tests are
in `tests/test_fourth_pass_outage.py` and `tests/test_fourth_pass_fills.py`.

Existing tests changed (the intent is kept and the reason is documented in each test):

- `test_second_pass.py::test_s04_unreachable_broker_blocks_until_the_order_is_stale`
  is now `..._keeps_blocking_however_old_the_order`. The F-07 policy reversal means an
  order that cannot be verified is never auto-released.
- `test_remediation_orders.py::test_unresolved_entry_is_not_duplicated_on_later_cycles`
  now also accepts `entry-blocked`, the stricter F-06 gate. It still asserts that no
  duplicate order is sent.

## Next

Polygon limiter and timeouts, sentiment and VIX caching, optional-service noise, the
manual order-release tool, retraining completeness gate, `setup.sh` pip bootstrap,
`.dockerignore`, healthcheck and dashboard states, the remaining scenario tests, and docs.
