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

## Milestone 2: rate limiting, timeouts, manual order release, optional services

- **F-04/F-05 for market data:** the Polygon client gets real pool timeouts, no
  urllib3 retries, and the shared limiter (5/min by default, configurable).
  `get_client` is cached per key, and sentiment and risk metrics use it.
- **F-07:** `tools/reconcile_order.py` is a dry run by default. It refuses a
  release when the broker shows an unbooked fill, and journals each release
  as `released_manual`.
- **F-09:** Discord no longer calls `get_account` when unconfigured. The
  "not configured" notice is logged once, failures are throttled, and the
  webhook URL is never logged.
- **F-09/F-12:** SearXNG and sentiment retry later instead of every cycle or
  never; the RSS fetch has a timeout; VIX is cached and validated.

Tests: 392 passed.

## Milestone 3: model publication gate, Dec 18 fixture

- **F-13:** a model is published only with complete training data (every
  ticker ≥ 200 rows). Retraining is isolated per strategy, and
  `accuracy=None` is fixed.
- **Dec 18 ledger replay:** reproduces the persisted cash budgets (stable
  exactly; risky1 to 1e-4) and the sizing.

Tests: 402 passed.

## Milestone 4: tooling and observability

- **F-15:** `setup.sh` bootstraps pip inside uv venvs, and the non-RL pinned
  install drops the RL pins and the torch index. `.env.*` is kept out of
  images and git.
- **F-16:** the healthcheck reports `degraded` and `fault`, and the dashboard
  shows DEGRADED and FAULT.
- **Test-suite guard:** `tests/conftest.py` refuses every non-loopback
  connection. Before it existed, one early dashboard test attempted three
  connections to paper-api.alpaca.markets with placeholder keys; the proxy
  refused all three.
- **Docker:** a variant image was built (x86_64, without RL, using this
  environment's proxy CA during the build only). The suite inside it, with
  `--network none`, gave 396 passed, 1 failed (RL test, no gymnasium) and
  1 skipped (needs a git checkout). Env files were absent from `/app`.

Tests: 406 passed.

## Milestone 5: scenario tests, simulation CLI, documentation

- **Scenario tests:** `tests/test_fourth_pass_scenarios.py` adds 12 tests:
  - kill switch vs outage;
  - interrupted liquidation and restart;
  - restart between partial fills;
  - post-outage discrepancy;
  - two strategies sharing one account and key;
  - optional services down;
  - steady DEGRADED status;
  - the CLI itself.
- **Simulation CLI:** `tools/outage_simulation.py` runs the real loop and
  watchdog against fakes, with no network and a temporary database.
- **F-17 (found by the CLI):** status flapped RUNNING/DEGRADED during a
  market-data outage, and storage outages were never closed. Both are fixed.
- **Documents:** `ENGINEERING_AUDIT.md` §15, `FOURTH_PASS_VALIDATION.md`
  (16 sections), and the `docs/DEPLOYMENT.md` operating notes.
- **Final variant image (x86_64, no RL), `--network none`:** 408 passed,
  1 failed and 1 collection error (both need gymnasium), 1 skipped (needs a
  git checkout). The dec18 simulation passes inside the image.

Tests: 418 passed, 0 skipped, 0 deselected.

## Milestone 6: second-pass self-review

- **F-18 (found by probing the classifier):** captive-portal HTML
  (`requests` JSON decode error), corrupted compressed bodies and cut-off
  transfers were classified as internal faults. They are now outages.
  Commit `6e2a145`.
- **Classification test:** `test_outage_and_fault_classification`, 20
  parametrized cases in `tests/test_fourth_pass_scenarios.py` (now 32
  tests). Exactly 3 fail against the pre-fix classifier.
- **Final variant image of `6e2a145` (x86_64, no RL), `--network none`:**
  428 passed, 1 failed and 1 collection error (both need gymnasium),
  1 skipped (needs a git checkout). The dec18 simulation passes inside the
  image. Env files were absent from `/app`.
- **Unpinned core install:** 425 passed, 1 failed and 2 collection errors
  (gymnasium, vectorbt).
- No other defect was found in the self-review (see the final report).

Tests: **438 passed, 0 skipped, 0 deselected.**

## Status

**Current task:** complete. Final report delivered.

**Confirmed findings:** F-01 to F-18 (`ENGINEERING_AUDIT.md` §15.2).

- Critical: F-01.
- High: F-02 to F-08 and F-11.
- Medium: F-10, F-13 and F-15.
- Low/Medium: F-09 and F-18.
- Low: F-12, F-14, F-16 and F-17.

**Changes completed:** all 18 findings are fixed, with regression tests. No
strategy, feature, threshold, budget or schema change.

**Tests performed:**

- The pinned suite: 438 passed.
- The unpinned core install: 425 passed, 1 failed and 2 collection errors,
  all from optional RL and backtest extras that the core install omits.
- The variant image: see milestone 6.
- Pre-fix reproductions on `c99c4d0`.

**Outstanding (owner or physical host):**

- Build the real `--with-rl` image.
- Validate on the Acer V7: tests in the image, the supervised session, and
  the network drill (`FOURTH_PASS_VALIDATION.md` §10–11).
- ARM64 build and tests.
- Confirm the real API rate limits.
- Decide policies P-1 to P-7.
- Still open from earlier passes: H-3, H-4, M-4, M-5, M-7.

**Known limitations:**

- Nothing has run against Alpaca, Polygon, the Acer or ARM64.
- The 429 provider is unverified.
- The SDK hardening relies on private attributes, guarded so the bot refuses
  to run if they change.

**Recommended next action:** on the Acer, run `FOURTH_PASS_VALIDATION.md` §10
steps 1–6, then one supervised paper session and the §11.2 drill, before any
unattended run.
