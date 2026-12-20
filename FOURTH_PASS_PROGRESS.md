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

## Milestone 7: independent review of `0ea5f1b` (R1 to R7)

Branch: `claude/independent-review-fixes`, created from `0ea5f1b` (the tip of
`claude/cool-curie-rv9ccr`) with a clean tree. No later work existed on it.
History was not rewritten. `main` and `acer-integration-fixes` are untouched.

**The reviewer's probes.** `tests/test_independent_reliability.py` was added
unchanged in `c14eca1` (sha256 `97aad54e74c3f17d...`). It was then run
unchanged on `0ea5f1b`: **19 failed, 3 passed**, as the review expected. The
19 failures are the 14 probe functions and their parametrized cases; the 3
passes are the positive controls. After `83b651a`: **22 passed**. No probe
was edited, skipped or replaced: the private functions the probes use
(`_apply_order_state`, `broker_position_qty`) kept their names, and the
concurrency barrier is still reached.

| ID | Commit | Before (on `0ea5f1b`) | After |
|---|---|---|---|
| R1 | `e427ba3` | After a lost acknowledgement on one ticker, the next ticker of the same cycle still opened a position | An order with an unknown outcome stops every later entry of the strategy at once, in the same cycle and after a restart. Exits proceed |
| R2 | `7f42e1d` | A "filled" report with a null, empty or zero quantity was booked; 50 filled for 5 requested created inventory; an oversized sell became terminal `reconcile_error` (a false release); NaN or inf positions were authoritative | Contradictory reports are booked as nothing and the order stays open as `inconsistent_fill`, blocking entries. Non-finite quantities are unknown everywhere |
| R3 | `b7c4d07` | A price revision with no new quantity booked $528 instead of $530; a stale snapshot reopened a terminal order | Every order-row write is a compare-and-set on (status, filled quantity). A terminal row is never reopened. The stored average is always the booked one; a revised final price is quarantined |
| R4 | `bac3c50` | 7 pending lookups under 429 (Retry-After 300) tripped the watchdog at 1800 s; `penalize` overflowed at the 1025th call | A rate-limit wait reports progress every 60 s from the waiting thread itself; one wait is bounded (360 s) and a pass stops at the first rate limit and rotates. `penalize` saturates. Real hangs and SIGTERM are still detected |
| R5 | `b8b177a` | A frame with a zero or NaN close skipped the stop; a rejected stop printed "closed SPY" | An invalid close runs only the protective checks, against a broker quote. Exit messages, the journal and the kill-switch alert report what was confirmed |
| R6 | `41ce1c5` | Two workers both submitted SPY: the open-order check ran outside the reservation | The symbol check, the unknown-outcome check and the reservation are one transaction, for buys and (new) for sells. The transaction ends before broker I/O |
| R7 | `83b651a` | `BadResponse("<html>502 Bad Gateway</html>")` let the cycle report ready; `KeyError("timeout")` was classified as a timeout | Programming errors are never outages. A non-JSON Polygon body is a server error; the fetcher keeps the HTTP status. Only a usable frame clears a market-data outage |

**Regression tests.** `tests/test_review_fixes.py` has 78 tests covering:
- immediate submission and later reconciliation;
- recovery with fresh broker evidence;
- process restart;
- concurrent writers (threads, and four separate processes on one database);
- partial sells;
- rate-limit recovery;
- an intentional SIGTERM during a rate-limit wait;
- classification both ways;
- the fetcher against a local 127.0.0.1 server.

Each group was run against the code before its fix with the tests in place,
and failed as expected except the stated controls:

| Finding | Tests failing before the fix | Passing controls |
|---|---|---|
| R1 | 4 of 5 | the protective-exit test |
| R2 | 14 of 22 | |
| R3 | 5 | the restart test |
| R4 | the storm, rotation and hang tests | SIGTERM |
| R5 | 3 | 5 |
| R6 | 6 of 7 | the exit-not-blocked test |
| R7 | 20 of 28, and both `run_cycle` recovery tests with only that change reverted | 8 |

One existing test changed meaning (R2 reverses a fourth-pass policy):
`test_s04_oversized_sell_fill_does_not_crash_reconciliation` now expects
`inconsistent_fill` and blocked entries instead of a terminal
`reconcile_error`. The change is commented in the test.

**Commands (pinned venv, Python 3.11.18, no torch):**

```bash
python -m pytest tests/test_independent_reliability.py -v -p no:cacheprovider
python -m pytest tests/test_review_fixes.py -q -p no:cacheprovider
python -m pytest tests/ -q -p no:cacheprovider
python -m tools.outage_simulation --strategy stable --scenario dec18
python -m tools.outage_simulation --strategy stable --scenario week
python -m tools.outage_simulation --strategy stable --scenario flapping
python -m tools.outage_simulation --strategy risky1 --scenario dec18
python -m tools.outage_simulation --strategy risky1 --scenario week
python -m tools.outage_simulation --strategy risky1 --scenario flapping
```

**Results at the branch tip (code as of `83b651a`, plus one P-8 test):**
- Probes: 22 passed.
- Full suite: **538 passed**, 0 skipped. That is 438 earlier tests, 22 probes and 78 regression tests.
- All six simulations exit 0, each with 5 of 5 checks passing and 0 watchdog failures.
- Maximum heartbeat age, against the 1800 s limit:

| Scenario | stable | risky1 |
|---|---|---|
| dec18 | 299.1 s | 293.2 s |
| week | 300.0 s | 300.0 s |
| flapping | 274.0 s | 287.0 s |

**Unchanged:** budgets, strategy signals, risk thresholds, timeouts (the
watchdog stays at 1800 s) and paper-only defaults. No schema migration (the
new status `inconsistent_fill` is a value in the existing column).

**Not done, as the review asked:** §10 step 6 of `FOURTH_PASS_VALIDATION.md`
(see policy P-9). No Docker, Acer V7, Oracle, deployment, service start or
real account was used. The Dec 18 backup and the six-position ledger were not
touched. Physical Docker validation and the supervised paper session are left
to the owner.

**Policy decisions for the owner (P-8, P-9).** These are added to
`ENGINEERING_AUDIT.md` §15.5:

- **P-8:** an unbookable or contradictory broker fill keeps its order open
  as `inconsistent_fill`, blocking new entries of the strategy, until a later
  broker report is consistent or a human resolves it. The release tool
  (`tools/reconcile_order.py`) refuses it whenever the quantity the operator
  sees filled at the broker differs from the booked quantity, because the
  difference would be lost. A release that matches the booked quantity
  passes, as before. How to resolve a real unbooked fill is the owner's
  decision.
- **P-9:** the repository's compose file publishes the dashboard as
  `8501:8501`, on all interfaces. On the Acer the dashboard is bound to
  loopback and reached by SSH tunnel. Keep that binding, and do not run
  `docker compose up -d` from §10 step 6 until the owner has decided.

**Process note:** an ad-hoc debugging script of mine imported `core.logger`
from the repository root without `SINGHQUANT_DB_PATH`. The module creates
the default `trades.db` on import, by design. That empty file made
`test_smoke_imports_pass_without_network_or_credentials` fail once. I
identified the cause, removed the file and reran; no test creates it.

## Milestone 8: owner policies P-8 and P-9

The owner decided P-8 (contradictory fills) and P-9 (dashboard binding).
This was after an independent reviewer had re-run the 538 tests and the six
simulations at `4284799`. Same branch, `claude/independent-review-fixes`.
History was not rewritten.

**The reviewer's acceptance tests.** `tests/test_owner_policies.py` was
committed unchanged in `b73ca9b` (sha256 `c47c9a1f7862159d...`).

| Code | Result |
|---|---|
| `4284799` | **5 failed, 1 passed**, as expected (the pass is the control) |
| After P-9 (`ce1f8db`) | 4 failed |
| After P-8 (`6792f07`) | **6 passed** |

The 22 original probes are unchanged (sha256 `97aad54e74c3f17d...`) and
pass.

| Commit | What |
|---|---|
| `b73ca9b` | the six acceptance tests, unchanged |
| `ce1f8db` | P-9: dashboard published on `127.0.0.1:8501:8501`; Streamlit still on `0.0.0.0` inside the container; `docs/REMOTE_ACCESS.md` (SSH tunnel, Tailscale, Acer V7, Azure, Oracle); §10 step 6 gated on owner approval and steps 1–5 passing on the physical host; 2 compose tests |
| `6792f07` | P-8: durable dispute records and append-only evidence; automatic resolution only from consistent broker evidence; an audited manual `resolve` (dry run, operator, note, `--confirm`); release refused for any disputed order; protective exits of settled disputed buys; schema version 2; 28 tests |
| `d2ccdad` | P-8: a dispute older than 1 h is alerted as `FILL DISPUTE UNRESOLVED` with the resolution procedure, not "release it"; 3 tests |
| (this commit) | documentation |

**P-8 before and after** (details in `ENGINEERING_AUDIT.md` §15.7):

| Requirement | Before (`4284799`) | After |
|---|---|---|
| 1. Matching quantity does not release a price dispute | released; the $2 cost difference disappeared | every release of a disputed order is refused |
| 2. Not-found, missing price, outage do not erase it | each overwrote `inconsistent_fill` and freed entries | each is added to the evidence; the order stays disputed and blocking |
| 3. Survives restarts, failures, transitions | only the status column carried it | `fill_disputes` + `fill_dispute_evidence`; tested across four separate interpreters |
| 4. Automatic recovery | a consistent report ended it, but so did inconclusive ones | only a consistent final report (booked once, same transaction) |
| 5. Audited manual resolution | none (release only) | `tools.reconcile_order disputes` / `resolve`; dry run by default; operator, note and `--confirm`; original evidence kept; never a write-off |
| 6. Exits, no duplicates | a disputed buy blocked every sell of the symbol | a settled disputed buy no longer blocks selling the booked shares; a disputed buy that may still fill, or a disputed sell, still blocks; the reservation and compare-and-set rules are unchanged |

**Regression tests.** `tests/test_p8_fill_disputes.py`, 31 tests:
- Restarts during a dispute, in four separate interpreters.
- A crash in the middle of a manual resolution: everything rolls back.
- A race between a manual and an automatic resolution.
- Every refusal, each leaving every row unchanged.
- Buy and sell corrections.
- Protective exits.
- The alert for a long-running dispute.
- The version-1 to version-2 migration.

Negative checks:
- With the P-8 code removed: 25 of the first 28 fail, and the 3 controls
  pass.
- With only the exit exemption disabled: the exit test fails.
- The alert cases fail without the alert change.
- Two compose tests cover P-9.

Changed tests, both from deliberate changes:
- Two storage assertions now compare with `SCHEMA_VERSION` instead of the
  literal 1.
- The review test that allowed a release matching the booked quantity now
  expects every release of a disputed order to be refused. That is P-8.

**Schema change and migration risks.** `SCHEMA_VERSION` 1 → 2. It is
additive: two tables and their indexes, migrated in one transaction by the
`migrate` service. A scratch version-1 database was migrated, then checked:
- `check` reports `schema 1 (code expects 2)` before the migration and
  never migrates;
- the read-only dashboard raises `SchemaNotReady` until the migration;
- the code from `4284799` raises `SchemaTooNew` on the migrated file.

There is no down-migration, so a code rollback needs the pre-deployment
backup (validation §13). Importing `core.logger` from this branch without
`SINGHQUANT_NO_AUTO_MIGRATE=1` (for example `tools.reconcile_order`) also
migrates. Take the backup first.

**Results** (pinned venv, Python 3.11.18, no torch):
- Probes: 22 passed.
- Acceptance tests: 6 passed.
- `test_p8_fill_disputes.py`: 31 passed.
- Full suite: **577 passed**, 0 skipped: 538 earlier + 6 acceptance +
  2 compose + 31 P-8.
- No stray `trades.db`.
- Outage simulations: repeated at `6792f07` and again at `d2ccdad`. All six
  exit 0 with 5 of 5 checks, no watchdog failure and no order while the
  broker was unreachable. Maximum heartbeat age against 1800 s, identical
  both times and to milestone 7:

| Scenario | stable | risky1 |
|---|---|---|
| dec18 | 299.1 s | 293.2 s |
| week | 300.0 s | 300.0 s |
| flapping | 274.0 s | 287.0 s |

Commands are as in milestone 7, plus
`python -m pytest tests/test_owner_policies.py tests/test_p8_fill_disputes.py -v -p no:cacheprovider`.

**Unchanged:**
- strategy signals, budgets, model features, risk thresholds;
- live-trading safeguards, paper-only defaults;
- the watchdog (1800 s).

**Not done:**
- No image built and no container started. `docker compose config` was run
  on a scratch copy only.
- Nothing ran on the Acer V7, Azure, Oracle or ARM64, or against a real
  account.
- §10 step 6 stays gated.

## Milestone 9: P-8 follow-up (review of `b931d81`)

A further independent review of `b931d81` found three P-8 defects and an
outdated deployment guide. Same branch, `claude/independent-review-fixes`.
Ancestry was verified: the remote tip was `b931d81`, with no later work.
History was not rewritten.

**The reviewer's tests.** `tests/test_p8_followup.py` was committed unchanged
in `059cab6` (sha256 `ebc085602d1a3910...`), then run before any edit:

| Code | Result |
|---|---|
| `b931d81` | **9 failed, 1 passed**, as the reviewer reported. The pass is the control. The failures are in three test functions: inconclusive status (4), contradictory status and quantity (4), price correction after a partial exit (1) |
| `7126222` | **10 passed** |

The 22 original probes (sha256 `97aad54e74c3f17d...`) and the six policy
tests (`c47c9a1f7862159d...`) are unchanged and pass.

| Commit | What |
|---|---|
| `059cab6` | the reviewer's ten tests, unchanged |
| `7126222` | the three fixes below, and 63 tests in `tests/test_p8_followup_fixes.py` |
| (this commit) | the deployment guide (§10, §13) and documentation |

**Before and after** (details in `ENGINEERING_AUDIT.md` §15.8):

| Item | Before (`b931d81`) | After |
|---|---|---|
| 1. Shared fill rules | A 5-share order reported "filled" or "rejected" with 2 booked 2 shares, spent $200 and flagged nothing, at submission and at reconciliation, for buys and sells | `portfolio.fill_report_problem` is the one rule for the engine and the planner. The report books nothing; the reservation and evidence are kept; entries are blocked. Partial fills are unchanged; rounding within 1e-6 is accepted |
| 2. Conclusive evidence | A stale `partially_filled` snapshot, an unknown status, or "filled" / "rejected" with 2 of 5, repeating the booked figures, cleared the dispute | Only a final, consistent report clears it; anything else is evidence, repeats counted. A genuine non-final fill is booked, but the order stays disputed with the unfilled balance reserved. The valid final `canceled` report still resolves once |
| 3. Allocated correction | 2 @ 100, 1 sold @ 80, corrected to 101 gave 1 @ 102, realized 0, cash −2 | 1 @ 101, realized −1, cash −2, derived by replaying the ledger's average-cost history. Unreliable history refuses with a specific message and the dispute stays open. The journal row is written in the same transaction. The dry-run plan is recomputed and must match |
| 4. Deployment guide | §10 fetched and checked out `claude/cool-curie-rv9ccr` and built over the live image | §10 uses the reviewed commit of this branch by its full ID, verified before the build. Staging is separate from activation: worktree, `singhquant:staged`, rehearsal on a copy. A verified schema-1 backup is kept outside `./database`. The older dashboard on 127.0.0.1:8501 is handled; one writer only; step 6 is still gated. The §13 rollback restores the final backup and the kept old image, and never starts the old compose dashboard, which publishes 8501 on every interface |

**Negative checks:**
- On `b931d81`'s code: 30 of the 63 new tests fail, and the 33 controls
  pass.
- With only the item-2 check disabled: 5 of its tests fail.
- With only the shared rule disabled: 10 fail.
- The racing test asserts that both orderings occurred. Without jitter the
  resolution always won, so the old code passed; with jitter it fails on the
  old code.
- No existing test was changed.

**Database checks:**
- A version-1 copy with the six synthetic December 18 fills migrates twice,
  with every historical row unchanged and the new tables empty. This runs
  as a test.
- The guide's own database steps were also run offline:
  - the "live" file was written by the old code (`0ea5f1b`);
  - the backup with the old code and the final backup with the new code
    both verify, stay at schema 1 and have the same sha256;
  - the rehearsal copy migrates twice;
  - the guide's comparison script printed `definition changed: none`,
    `rows changed: none`, the two added tables and `schema 1 -> 2`.
- No schema change in this milestone.

**Results** (pinned venv, Python 3.11.18, no torch):
- Reviewer's follow-up tests: 10 passed.
- `test_p8_followup_fixes.py`: 63 passed.
- Full suite: **650 passed**, 0 skipped (577 + 10 + 63).
- No stray `trades.db`.
- Outage simulations at `7126222`: all six exit 0 with 5 of 5 checks, no
  watchdog failure and no order while the broker was unreachable. Maximum
  heartbeat age is identical to milestones 7 and 8:

| Scenario | stable | risky1 |
|---|---|---|
| dec18 | 299.1 s | 293.2 s |
| week | 300.0 s | 300.0 s |
| flapping | 274.0 s | 287.0 s |

Commands:

```bash
python -m pytest tests/test_p8_followup.py -q --tb=short
python -m pytest tests/ -q -p no:cacheprovider
for strategy in stable risky1; do for scenario in dec18 week flapping; do python -m tools.outage_simulation --strategy "$strategy" --scenario "$scenario" || exit 1; done; done
```

**Unchanged:**
- strategy signals, budgets, model features, risk thresholds;
- live-trading safeguards, paper-only defaults;
- the watchdog (1800 s).

**Not done:**
- No image built and no container started; Docker is not available here.
- Nothing ran on the Acer V7, Azure, Oracle or ARM64, or against a real
  account.
- §10 step 6 stays gated.

## Status

**Current task:** the P-8 follow-up is complete on
`claude/independent-review-fixes` (milestone 9). The fourth-pass report for
`claude/cool-curie-rv9ccr` (`0ea5f1b`) stands as delivered.

**Confirmed findings:**
- F-01 to F-18 (`ENGINEERING_AUDIT.md` §15.2): all fixed.
- R1 to R7 (milestone 7): all fixed.
- P-8 and P-9 (§15.7): decided by the owner and implemented.
- The P-8 follow-up items 1 to 4 (§15.8): fixed.

**Tests:** 650 passed in the pinned venv. The six outage simulations pass.

**Outstanding (owner or physical host):**

- Build the real `--with-rl` image and run the suite inside it. Expected:
  649 passed, 1 skipped (inferred from the venv; not observed in an image).
- Validate on the Acer V7 (`FOURTH_PASS_VALIDATION.md` §10–11):
  - steps 0–5 (staging):
    - verify the reviewed commit;
    - take a verified schema-1 backup;
    - build `singhquant:staged` in a worktree;
    - run the tests and the six simulations in that image;
    - rehearse the upgrade on a copy;
  - only then, and only with owner approval, step 6 (activation). Before
    starting, stop the older manually started dashboard on 127.0.0.1:8501
    and every other writer;
  - after step 6, confirm `docker compose port dashboard 8501` prints
    `127.0.0.1:8501`;
  - the supervised session and the network drill.
- ARM64 build and tests.
- Confirm the real API rate limits, and how real Alpaca and Polygon replies
  look under 429 and 5xx.
- Confirm how real Alpaca labels partial fills, reports price corrections
  and rounds fractional quantities, against the 1e-6 tolerance.
- Rehearse the disputed-fill procedure (`docs/DEPLOYMENT.md`) on a copy of
  the database, never on the live one, before relying on it.
- Decide policies P-1 to P-7.
- Still open from earlier passes: H-3, H-4, M-4, M-5, M-7.

**Known limitations:**

- Nothing has run against Alpaca, Polygon, the Acer, Azure, Oracle, Docker
  (beyond `compose config`) in this pass, or ARM64.
- Broker behaviour, including every dispute path, is from FakeAlpaca. How
  real Alpaca reports price corrections and late fills is not verified.
- The manual resolution trusts the operator's reading of the broker's fill
  record. It checks that reading against the last recorded broker report,
  but it cannot fetch the broker's fill activities itself.
- A buy correction refuses, by design, in three cases:
  - the history after the fill holds a write-off, an earlier dispute
    resolution or another non-fill event;
  - the history does not replay;
  - unbooked shares came around a sale.

  These need an owner decision.
- A broker quantity outside the 1e-6 rounding tolerance is disputed (fail
  closed).
- Schema version 2 has no down-migration (see validation §13).
- The SDK hardening relies on private attributes, guarded so the bot refuses
  to run if they change.

**Recommended next action:**
1. Review commits `059cab6`, `7126222` and the documentation commit.
2. On the Acer, run `FOURTH_PASS_VALIDATION.md` §10 steps 0–5 for the
   reviewed commit.
3. Owner approval for step 6.
4. Run one supervised paper session before any unattended run.
