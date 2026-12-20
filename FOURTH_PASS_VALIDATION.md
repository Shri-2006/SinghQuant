# Fourth-Pass Validation Report

- **Branch:** `claude/cool-curie-rv9ccr`.
- **Deployment revision:** a reviewed commit on `claude/independent-review-fixes`,
  which contains this work and the later fixes. §10 deploys that commit by its
  full ID.
- **Base:** `c99c4d0` on `acer-integration-fixes`, verified identical, with no
  extra commits.
- **Findings:** recorded in detail (F-01 to F-18) in `ENGINEERING_AUDIT.md`
  section 15.

How evidence is labelled in this report:

- **Confirmed:** observed in this session, by a test, a command or the
  installed source code.
- **Code-based conclusion:** follows from reading the code, but was not
  observed on the real system.
- **Hypothesis:** needs the raw logs or a physical test on the Acer host.
- **Owner-reported:** facts about December 18 as given in the assignment.
  The raw logs and database stayed on the Acer and were **not** available
  here, and nothing below invents their contents.

What this session did **not** do:

- contact Alpaca, Polygon, FRED, SearXNG or Discord;
- use any credential;
- touch a real database;
- deploy anything;
- run on the Acer V7 or on ARM64.

---

## 1. Executive summary

**The December 18 failure is explained.** The cause is a code-based
conclusion that is consistent with every owner-reported fact, and it has been
corrected:

1. A DNS outage made the first broker call of every cycle raise.
2. The exception reached a generic handler that slept **without writing a
   heartbeat**. The thread was alive and retrying, but silent.
3. The watchdog correctly treated 30 silent minutes as a hang and exited the
   process.
4. Each restart repeated this, about 30 minutes later.
5. Docker's temporary `on-failure:2` budget ran out after the third exit.
6. Connectivity came back at about 16:20 EST, when no process was running
   any more.

**The fix keeps the watchdog's timeout and makes outages visible and
survivable:**

- A broker or market-data outage is now a **DEGRADED** state: alive, not
  ready, and with a reason.
- The bot retries with bounded, jittered backoff (30–300 s). The heartbeat
  stays fresh, logs are throttled, and alerts are sent after 15 minutes and on
  recovery.
- After an outage, new entries stay blocked until open orders and positions
  have been reconciled again.
- An internal programming fault is still treated as a failure: status FAULT,
  and liveness is **not** refreshed, so the watchdog still catches it.

The same review found and fixed further defects (18 findings in total). The
main ones:

- no request timeouts in either SDK;
- no shared rate limiting, plus SDK retry loops;
- partial fills booked at the wrong price;
- unverifiable orders auto-released after 48 h;
- no stop loss when market data was down;
- the kill switch liquidating before persisting its halt;
- incomplete training data published as a model;
- a crash-loop window that could never see 30-minute exit loops.

**Evidence (confirmed):**

| Suite | Result |
|---|---|
| Baseline at `c99c4d0` | 310 passed |
| Final pinned suite (`requirements-py311-pinned.txt` without torch) | **438 passed, 0 skipped, 0 deselected** |
| Pre-fix reproductions on `c99c4d0` | 12 of 16 outage tests fail; partial fills book $518.00 instead of $530.00 |
| Variant image of commit `6e2a145` (x86_64, no RL extras) | built; full suite in it with `--network none`: 428 passed, 1 failed and 1 collection error (both need gymnasium, an RL extra absent from this variant; 8 tests uncollected), 1 skipped (needs a git checkout) |

**Readiness:**

- Local development: ready.
- A controlled integration test on the Acer: ready to perform.
- A supervised Alpaca paper session: ready to begin, after the Acer steps in
  §10 pass.
- **An unattended seven-day paper test: not yet justified** (§16). Nothing
  here has run against the real broker, the real network stack or the Acer
  hardware.

---

## 2. December 18 incident analysis

### 2.1 What was reported (owner-reported, all times EST unless marked UTC)

| Time | Event |
|---|---|
| 09:31:34 | first completed cycle |
| 09:35:49 – 12:05:43 | 18 HTTP 429 log matches (09h: 5, 10h: 6, 11h: 6, 12h: 1) |
| 12:11:17 | first DNS failure |
| 12:16:41 | last completed cycle |
| 12:42:32 | first watchdog shutdown (run 2: 06:02:16 → 17:42:32 UTC) |
| 13:12:39 | second watchdog shutdown (run 3: 17:42:36 → 18:12:39 UTC) |
| 13:43:04 | third watchdog shutdown (run 4: 18:12:43 → 18:43:03 UTC) |
| ~16:20 | connectivity returned; container already `exited`, `Restarts=2`, `ExitCode=3`, `OOMKilled=false` |

Final state:

- both strategies STOPPED;
- safe mode None;
- six filled buys;
- every position matching the broker;
- no open broker orders;
- both SQLite checks passed.

Log pattern counts (overlapping):

| Pattern | Matches |
|---|---|
| retry exhaustion | 167 |
| DNS | 149 |
| unexpected error | 135 |
| data-fetch error | 22 |
| HTTP 429 | 18 |
| watchdog | 3 |

### 2.2 Mechanism (code-based conclusion, base `c99c4d0`)

1. `strategies/common.py::run_cycle` called `api.get_clock()` first, with no
   guard.
2. During the DNS outage this raised `requests.exceptions.ConnectionError`
   wrapping urllib3 `MaxRetryError` and `NameResolutionError`. This is the
   source of the "Max retries exceeded" (retry exhaustion) and "Failed to
   resolve" (DNS) patterns.
3. The exception reached `run_forever`'s generic handler:
   ```python
   except Exception as e:
       print(f"[{s}] Unexpected error: {e} - restarting in 60 seconds")
       sleep_fn(60)
   ```
   This printed the "unexpected error" pattern and slept 60 s without writing
   a heartbeat. The loop then repeated.
4. `run.py::Supervisor.check` declares a thread hung when its heartbeat is
   older than `WATCHDOG_HANG_SECONDS` = 1800 s. It then alerts and exits with
   `EXIT_WATCHDOG` = 3.
   - 12:42:32 − 30 min = 12:12:32, minutes after the last cycle completions
     at 12:12:09 and 12:16:41.
   - The thread caught first was most likely the one whose last heartbeat was
     earliest. **Which strategy that was is not confirmed** without the raw
     logs.
5. After each restart, startup completed. The first `get_clock()` then failed
   the same way, so liveness went stale again. That explains why runs 3 and 4
   lasted 30m03s and 30m20s: the 1800 s hang threshold plus a watchdog pass
   (30 s interval) and startup.
6. `--restart on-failure:2` allowed two restarts. The third exit was final
   (`Restarts=2`).
7. SAFE MODE needed 3 unclean exits that **started** within 3600 s. The runs
   started at 06:02, 17:42 and 18:12 UTC: at most two starts in any hour. So
   SAFE MODE was unreachable (`Safe mode: None`).

### 2.3 Reproduction (confirmed)

`tests/test_fourth_pass_outage.py::test_dec18_four_hour_dns_outage_never_trips_the_watchdog_and_recovers`
replays the timeline on a simulated clock:

- It seeds the six December 18 fills through the real execution path.
- It opens the DNS outage from 12:11:17 to 16:20 EST for both services.
- It drives the real `run_forever` and the real `Supervisor.check` every 30
  simulated seconds.

Results:

- On `c99c4d0` the simulation flags the thread hung at **12:42:04 EST**,
  28 s from the first real shutdown at 12:42:32. On the branch it never
  does.
- The outage is visible: DEGRADED, with reason "broker ... (network)".
- Right after recovery the bot reports PAUSED (market closed). At Monday's
  open it is RUNNING and ready.
- Inventory is untouched.

Run `python -m tools.outage_simulation --scenario dec18` to see the timeline.

### 2.4 Accounting cross-check (confirmed)

`tests/test_fourth_pass_dec18.py` replays the six fills against the
persisted strategy state:

- stable `cash_budget` reproduces **exactly** 0.10768960000004313;
- risky1 reproduces 150.7392282 (to 1e-4).

The engine reproduces the December 18 sizing, and no reservation exceeded
the available budget. The AAPL, MSFT and DIA fills came out slightly above the
$200 sizing target only through slippage (policy P-5).

---

## 3. Confirmed root causes

| # | Root cause | Evidence | Finding |
|---|---|---|---|
| 1 | Unguarded broker probe; generic handler sleeps without heartbeat; no outage vs fault distinction | reproduced (12/16 tests fail on base); code | F-01, F-02 |
| 2 | Crash-loop window 3600 s by start time cannot hold 30-minute exits | reproduced; code; matches `Safe mode: None` | F-03 |
| 3 | No request timeouts in alpaca-trade-api 3.0.0, polygon-api-client 1.16.3 or feedparser | installed source + local stalled-server tests | F-04 |
| 4 | Per-thread pacing only; Polygon urllib3 retries 429 immediately (0.1 s backoff, 3 retries); Alpaca SDK blocking 3 s retries on 429/504, including `POST /orders` | installed source + local 429 server tests | F-05 |
| 5 | Reconciliation gate armed once at startup only | code; tests | F-06 |
| 6 | 48 h auto-release of unverifiable orders; any 404 = not found | code; tests | F-07 |
| 7 | No exit path without a market-data bar | code; tests | F-08 |
| 8 | Partial-fill increments priced at cumulative average; no compare-and-set | reproduced ($518 vs $530) | F-11 |

Root causes 3 to 8 did **not** cause December 18. They are latent defects
that a long outage, a partial fill or a 429 burst would expose.

---

## 4. Rejected hypotheses

| Hypothesis | Verdict | Reason |
|---|---|---|
| The watchdog timeout (1800 s) is too short | **Rejected** | The thread was not slow, it was silent: no heartbeat at all while retrying. Any timeout would eventually fire. Raising it would only delay detection of real hangs. |
| The process crashed on its own (exception, OOM) | **Rejected** | `ExitCode=3` is `EXIT_WATCHDOG`; `OOMKilled=false`; process history says `watchdog_exit` three times. |
| The database was corrupted or locked | **Rejected** | quick_check and integrity_check passed; six ledger events match six positions and the broker. |
| An order was duplicated or lost during the outage | **Rejected** | No order was placed after 12:16 (no completed cycle), zero open broker orders, positions equal the broker. |
| The 429s caused the shutdowns | **Rejected as the cause** | The last 429 was at 12:05:43, before the DNS failures. The shutdowns follow the DNS outage with the 30-minute watchdog period. |
| The 429s came from Polygon | **Unverified (most likely)** | Polygon's free tier (5/min) was shared by both strategies, the sentiment fetcher and the risk metrics, without a shared limiter, and its client retried 429 immediately. Alpaca's limit (about 200/min) is far above this workload. **Needs the raw log lines:** the URL in each 429 names the host. |
| A specific strategy hit the watchdog first | **Unverified** | Needs the raw logs (the watchdog alert names the thread). |
| Docker's restart policy caused the outage to become permanent | **Contributing, not root** | `on-failure:2` ended the restarts, but each restart would have failed the same way until 16:20. With the fix no exit occurs at all during an outage. |

---

## 5. Changes implemented

Commits on the branch (all pushed), in order:

1. `2d66e0e` Survive network outages without watchdog loops; fix partial-fill
   accounting.
2. `2059b7b` Rate-limit and time out market data; manual order release; quiet
   optional services.
3. `c2bc0f4` Gate model publication on complete training data; Dec 18 sizing
   fixture.
4. `c56d98f` setup.sh works in uv venvs; keep env files out of images; show
   DEGRADED/FAULT.
5. `22c507d` setup.sh: non-RL pinned install no longer needs the torch wheel
   index.
6. `617b956` Adversarial scenario tests, outage simulation CLI, steady
   DEGRADED status.
7. `c91a2de`, `8ef439b` and `aa3739c`: documentation (this report, audit §15,
   deployment notes, progress log).
8. `6e2a145` Treat non-JSON service replies and broken transfers as outages
   (F-18, found in the second-pass self-review).
9. The final commit: documentation for F-18 and the final test counts.

New modules:

- `core/resilience.py`: exception classification, ServiceHealth, backoff,
  log throttling.
- `core/ratelimit.py`: shared limiter, Retry-After, shutdown event.
- `dashboard/status.py`
- `tools/reconcile_order.py`
- `tools/outage_simulation.py`
- `tests/outage_sim.py`

Behaviour changes, by area:

- **Outages:**
  - DEGRADED, backoff, throttled logs, alerts, recovery;
  - the reconciliation gate is re-armed after any outage;
  - protective exits on broker quotes while market data is down;
  - start-up storage retries.
- **Faults:** FAULT status without a liveness refresh; supervisor messages
  that name the failure; a 6 h crash-loop window counted by end time.
- **Network hygiene:**
  - timeouts everywhere;
  - SDK retries disabled;
  - one limiter per (provider, key), honouring Retry-After and stopping on
    shutdown;
  - optional services cached and throttled;
  - the webhook URL is never logged.
- **Orders and fills:**
  - correct incremental fill price;
  - compare-and-set bookings;
  - invalid numbers rejected;
  - `inconsistent_fill`;
  - no age-based release; strict not-found; manual release tool;
  - kill switch halts first.
- **Models:** publication needs complete training data; per-strategy retrain
  isolation; `accuracy=None` no longer crashes.
- **Tooling:** `setup.sh` pip bootstrap in venvs only; the non-RL pinned
  install without the torch index; `.env.*` excluded from images and git;
  healthcheck `degraded`/`fault`; the dashboard shows DEGRADED and FAULT.
- **Unchanged:** strategy logic, features, labels, hyperparameters, risk
  thresholds, budgets, position sizes and the watchdog timeout. No schema
  change in the fourth pass (`SCHEMA_VERSION` stayed 1). Owner policy P-8
  later raised it to 2 (additive; see §13).

---

## 6. Regression test results

### 6.1 Main suite: pinned Python 3.11.18, `requirements-py311-pinned.txt` without torch

| Run | Collected | Passed | Failed | Skipped | Deselected |
|---|---|---|---|---|---|
| Baseline `c99c4d0` | 310 | 310 | 0 | 0 | 0 |
| Final (`6e2a145`) | 438 | **438** | 0 | 0 | 0 |

Command: `python -m pytest tests/ -q -p no:cacheprovider`, about 81 s.

New tests (128):

| File | Tests | Covers |
|---|---|---|
| `test_fourth_pass_outage.py` | 18 | Dec 18, 24 h, 7-day, flapping, one service down, close/reopen, fault/hang/death, SIGTERM, crash-loop, start during outage, DB locked |
| `test_fourth_pass_fills.py` | 22 | partial fills, idempotence, concurrency, out-of-order reports, invalid numerics, not-found rules, reservations |
| `test_fourth_pass_ratelimit.py` | 28 | limiter, Retry-After, shutdown, SDK timeouts and 429s against a local server |
| `test_fourth_pass_ops.py` | 25 | supervisor messages, release tool, Discord, SearXNG, sentiment, RSS, VIX, retraining, healthcheck, dashboard, setup.sh, env files |
| `test_fourth_pass_dec18.py` | 3 | ledger replay, sizing, slippage overdraft |
| `test_fourth_pass_scenarios.py` | 32 | kill switch vs outage, interrupted liquidation, restart between partial fills, post-outage discrepancy, two strategies sharing one account and key, optional services down, steady DEGRADED, simulation CLI; outage-versus-fault classification (20 parametrized cases) |

Existing tests changed (the intent is kept and the reason is recorded in
each test):

- `test_second_pass.py::test_s04_...`: renamed to
  `..._keeps_blocking_however_old_the_order`. This is the F-07 policy
  reversal.
- `test_remediation_orders.py::test_unresolved_entry_is_not_duplicated_on_later_cycles`:
  also accepts `entry-blocked` (the stricter F-06 gate). It still asserts that
  no duplicate order is sent.
- `test_infra_models.py::test_train_and_save_publishes_with_metadata`:
  trains on all tickers (F-13 completeness gate).
- `test_infra_lifecycle.py::test_liveness_and_readiness_are_reported_separately`:
  expects the new `degraded` / `fault` report keys.

No test was deleted, skipped or deselected.

Slowest tests:

| Test | Time |
|---|---|
| seven-day simulation | about 18–22 s |
| Dec 18 | about 9 s |
| close/reopen | about 8 s |
| 24 h | about 3 s |
| migration tests (real processes) | about 2 s each |

### 6.2 Pre-fix reproductions (confirmed)

- **Outage tests:** on `c99c4d0`, 12 of the 16 outage tests then present fail.
  The 4 that pass check behaviour that was already correct: flapping with
  5-minute gaps (never 30 silent minutes), a genuinely hung thread, a dead
  thread, and SIGTERM during the market-closed wait. The two tests added later
  (start during an outage, database locked) were not run on `c99c4d0`.
- **Partial fills:** on `c99c4d0`, booked $518.00 at $103.60; correct is
  $530.00 at $106.00.
- **F-17:** the steady-status test fails without its fix.
- **F-18:** against the pre-fix `core/resilience.py`, exactly 3 of the 20
  classification cases fail (truncated body, bad gzip, captive portal HTML).

### 6.3 Unpinned core install (`bash setup.sh` in a fresh pip-less uv venv)

Versions: pandas 3.1.2, numpy 2.4.6, scikit-learn 1.9.1, xgboost 3.2.0.

| Collected | Passed | Failed | Collection errors |
|---|---|---|---|
| 426 (12 uncollectable) | 425 | 1 | 2 |

- **The failure:** `test_engine.py::test_ppo_live_observation_...` needs
  gymnasium, an RL extra not in the core install. It is pre-existing.
- **The collection errors:** `test_backtesting.py` needs vectorbt, a backtest
  extra. `test_r1.py` needs gymnasium.

All three are optional extras that the core install deliberately omits. They
pass in the pinned environment.

There are 35 warnings: pandas `Pandas4Warning` for `df.dropna(inplace=True)`
in `core/features.py:83`, plus ResourceWarnings in older infra tests. These
are not errors. The pandas deprecation must be addressed before pandas 4
(feature code was deliberately left untouched).

### 6.4 Variant Docker image (confirmed, with limits; see §7)

- Built; the smoke test printed python 3.11.18, x86_64, numpy 2.2.6, pandas
  2.3.3, scikit-learn 1.7.2, xgboost 3.2.0.
- `docker run --rm --network none singhquant:fourth-pass-final python -m pytest
  tests/ -q -p no:cacheprovider --continue-on-collection-errors`, on the
  image of commit `6e2a145` (image id `sha256:7b9c2e1b4073…`, amd64):
  **428 passed, 1 failed, 1 skipped, 1 collection error.** Nothing was ignored or deselected.
  - The failure is the gymnasium RL test above (no RL extras in this variant).
  - The collection error is `test_r1.py` (8 tests), which also needs
    gymnasium.
  - The skip is `test_infra_compose.py:186` "not a git checkout", because
    `.git` is excluded from the image.
- `python -m tools.outage_simulation --scenario dec18` inside the image:
  `RESULT: PASS`.
- Earlier builds: the fourth commit gave 396 passed / 1 failed / 1 skipped,
  with `test_r1.py` ignored; `8ef439b` gave 408 passed / 1 failed / 1
  skipped / 1 collection error. The final documentation commit changes no
  code or tests, so the `6e2a145` result applies to it.
- `.env` and `.env.production` placed in the build context did **not**
  appear in `/app`.

### 6.5 Mandatory scenario coverage (assignment §17)

| # | Scenario | Test |
|---|---|---|
| 1 | 4-hour DNS outage | `test_dec18_four_hour_dns_outage_...` |
| 2 | 24-hour outage | `test_twenty_four_hour_outage_then_recovery` |
| 3 | 7-day operation with interruptions | `test_seven_day_operation_with_several_independent_interruptions` |
| 4 | Flapping | `test_intermittent_connectivity_flapping` |
| 5 | Alpaca down, Polygon up | `test_broker_down_market_data_up` |
| 6 | Polygon down, Alpaca up | `test_market_data_down_broker_up_keeps_protective_exits` |
| 7 | Both down | Dec 18, 24 h, 7-day |
| 8 | Repeated 429 across simultaneous strategies | `test_a_429_seen_by_one_strategy_pauses_the_other_...`, `test_limiter_is_thread_safe`, `test_retry_after_pauses_every_caller_...` |
| 9 | Retry-After | `test_retry_after_pauses_every_caller_and_is_capped`, `test_parse_retry_after*`, the SDK 429 tests |
| 10 | Broker accepts an order just before connectivity loss | `test_remediation_orders.py` `accept_then_raise` tests; `test_kill_switch_liquidation_interrupted_by_an_outage_...` |
| 11 | Submission and client-id lookup both fail | `test_unresolved_entry_is_not_duplicated_on_later_cycles`, `test_unresolved_order_keeps_its_budget_reservation_...` |
| 12 | Multiple partial fills | `test_partial_fills_book_the_true_incremental_cost`, `test_partial_sell_fills_...` |
| 13 | Restart between partial fills | `test_restart_between_partial_fills_books_each_increment_once` |
| 14 | Duplicate reconciliation | `test_repeated_reconciliation_books_each_fill_once`, `test_stale_order_snapshot_...`, `test_concurrent_reconciliation_threads_book_once` |
| 15 | Recovery with the six Dec 18 positions | Dec 18 test; `tools/outage_simulation.py` |
| 16 | Recovery with unresolved orders | `test_start_during_an_outage_stays_alive_and_reconciles_when_back` |
| 17 | Hung thread | `test_genuinely_hung_thread_is_detected` |
| 18 | Dead thread | `test_dead_strategy_thread_is_still_a_failure` |
| 19 | SIGTERM during backoff | `test_sigterm_during_outage_backoff_stops_promptly` |
| 20 | SIGTERM during the market-closed wait | `test_sigterm_during_market_closed_wait_stops_promptly` |
| 21 | Close and reopen during an outage | `test_market_close_and_reopen_during_an_outage` |
| 22 | Repeated restarts / crash loop | `test_repeated_thirty_minute_watchdog_exits_reach_safe_mode_...` |
| 23 | Position discrepancy after reconnection | `test_position_closed_at_the_broker_during_an_outage_is_flagged_...` |
| 24 | Missing marks during connectivity failure | `test_market_data_down_broker_up_keeps_protective_exits`; existing R-1 suspect tests |
| 25 | Kill-switch confirmation interrupted by an outage | `test_kill_switch_confirmation_survives_a_broker_outage_...`, `test_recovery_during_the_outage_cancels_...`, `test_kill_switch_confirmed_on_broker_quotes_...` |
| 26 | Failed emergency liquidation, then recovery | `test_kill_switch_liquidation_interrupted_by_an_outage_completes_after_restart` |
| 27 | Failed retraining | `test_incomplete_training_data_publishes_nothing_...`, `test_one_strategy_failing_does_not_stop_...` |
| 28 | Interrupted model publication | `test_infra_models.py` atomic publish and concurrent-publish tests |
| 29 | SQLite lock | `test_database_locked_by_a_backup_degrades_and_recovers` (startup state path); `test_remediation_budget.py` multi-process races |
| 30 | Log growth | `test_outage_retries_are_bounded_backed_off_and_logging_stays_small`, the 7-day log bound |
| 31 | Several strategies, one account and key | `test_two_strategies_sharing_one_account_ride_out_an_outage_...`, the shared-limiter tests, the second-pass S-03 tests |
| 32 | Unexpected termination with an ambiguous order | `test_start_during_an_outage_...` (unresolved order at start); interrupted-liquidation test |
| 33 | Duplicate execution, same symbol and bar | existing anti-churn tests (`test_engine.py`) |
| 34 | Invalid numerics | `test_invalid_broker_numbers_are_never_booked` (9 cases), `test_apply_fill_refuses_non_finite_values`, `test_vix_rejects_invalid_values` |
| 35 | Startup with optional services unavailable | `test_cycle_with_discord_fred_and_searxng_all_unavailable` and the ops tests |

Scenario 29 caveat: the lock is injected at `ensure_strategy_state`, the
first database call of a cycle. A lock **during** order reconciliation is
covered only indirectly: busy errors are classified as storage-busy wherever
they escape a cycle.

---

## 7. Dependency and environment limitations

| Item | Status |
|---|---|
| Python | 3.11.18 (uv-managed). The suite was not run on 3.13 in this pass |
| torch / stable-baselines3 | **Not installed:** download.pytorch.org returns 403 through this environment's proxy. The RL path (risky2, disabled by `FEATURE_FLAGS`) is not validated here |
| gymnasium, vectorbt | Present in the pinned venv; absent from the core install (by design) |
| Docker | A daemon was started locally (Docker 29.9.3, overlayfs, **x86_64**). A **variant** of the Dockerfile was built: `setup.sh --pinned` without `--with-rl`, plus this environment's proxy CA during the build only (removed from the image). **The real Dockerfile (`--pinned --with-rl`, `smoke_imports --require-rl`) was not built.** Compose was not started |
| ARM64 | **Not validated.** Every run here was x86_64 |
| Real services | None contacted. A test-suite guard in `tests/conftest.py` refuses non-loopback connections and drops proxy variables. Before that guard, one early version of a dashboard test attempted three connections to paper-api.alpaca.markets with placeholder keys; all were refused by the proxy (see audit §15.2) |
| `pip check` | not used to downgrade anything; versions follow `requirements-py311-pinned.txt` |
| SDK internals | `harden_client` (alpaca-trade-api 3.0.0) and `get_client` (polygon-api-client 1.16.3) rely on private attributes and refuse to run if those change |

---

## 8. Recommended Docker restart configuration

**Use the repository's `docker-compose.yml` unchanged:**

```yaml
trading_bots:
  init: true
  restart: unless-stopped
  stop_signal: SIGTERM
  stop_grace_period: 60s
  healthcheck:
    test: ["CMD", "python", "-m", "tools.healthcheck", "liveness"]
    interval: 60s
    timeout: 20s
    retries: 3
    start_period: 300s
```

Why not the temporary `--restart on-failure:2`:

- **Outages no longer cause exits.** With this branch, December 18 would
  have produced no exit at all, so the policy would not matter for that
  case.
- **Exits still happen for real failures:** a dead or hung thread, or a
  persistent internal fault. A finite Docker budget then leaves **no
  process at all**, so every strategy's positions are unmanaged.
- **run.py already bounds its own restarts:**
  - 3 unclean exits that ended within 6 h put the system into persistent
    **SAFE MODE**: no new entries, exits still managed, cleared only by
    `tools.safe_mode clear`.
  - After 5 unclean exits in the window, the watchdog **stops exiting**. The
    process stays up for the healthy strategies and alerts "STRATEGY THREAD
    FAILED - NOT RESTARTING".
  - A fatal startup error waits 5 minutes before exiting.

  So `unless-stopped` does not produce a tight or unbounded crash loop. The
  application's budget is reached first, and Docker also adds an increasing
  delay between restarts.

If a Docker-side cap is required anyway (policy P-7), set it above the
application budget, for example `--restart on-failure:6`. The application's
SAFE MODE and restart budget then act first, and Docker stops only when
run.py keeps exiting beyond its own budget.

For a `docker run` wrapper equivalent to compose:

```bash
docker run -d --name singhquant-bots --init --restart unless-stopped \
  --stop-signal SIGTERM --stop-timeout 60 \
  --env-file .env -e SINGHQUANT_DB_PATH=/app/database/trades.db \
  -e SINGHQUANT_MODEL_DIR=/app/model_artifacts \
  -v "$PWD/database:/app/database" -v "$PWD/model_artifacts:/app/model_artifacts" \
  --health-cmd "python -m tools.healthcheck liveness" --health-interval 60s \
  --health-timeout 20s --health-retries 3 --health-start-period 300s \
  singhquant:local python run.py
```

Limitation: plain Docker does not restart an *unhealthy* container. A hung
main thread shows as `unhealthy` and needs an operator, or the watchdog's own
exit.

---

## 9. Explanation of recovery behavior

States written to the `heartbeat` table, as shown by
`python -m tools.healthcheck report` and on the dashboard:

| Status | Alive | Ready | Meaning |
|---|---|---|---|
| RUNNING | yes | yes/no | normal cycle; not ready if a gate applies (model, reconciliation, SAFE MODE) |
| PAUSED | yes | yes/no | market closed; heartbeat every 5 min |
| DEGRADED | yes | no | an external dependency is failing; the reason names it, e.g. "broker outage (network) since ..., 12m, 13 consecutive failures: ..." |
| SUSPECT | yes | no | a risk reading could not be validated (unknown broker state) |
| HALTED | yes | no | the kill switch fired; follow-up liquidation is retried every cycle |
| FAULT | **liveness not refreshed** | no | an internal (programming) error, retried with backoff; the watchdog acts after 30 min |
| STOPPED | no | no | clean shutdown |

**Broker unreachable** (DNS, connection refused, timeout, 5xx, 429):

1. The cycle ends at the first broker call and writes DEGRADED.
2. Retries back off with equal jitter: 30–60 s, 60–120 s, 120–240 s, then
   150–300 s.
3. Waits are chunked with DEGRADED heartbeats, and SIGTERM ends a wait
   immediately.
4. The first failure is logged in full, then a summary every 10 min.
5. A `BROKER OUTAGE` alert is sent once after 15 min.
6. No order is sent and nothing is liquidated or written off. Positions
   cannot be managed while the broker is unreachable, and the alert says so.

**Market data unreachable, broker reachable:**

- The cycle continues. Marks come from validated broker quotes.
- Stop losses and a confirmed kill switch still act.
- There are no entries, model decisions or discretionary exits for symbols
  without a bar.
- The status stays DEGRADED, and the cycle sleep backs off up to 300 s.

**Recovery:**

1. The next successful call logs "RECOVERED after ...", and sends an alert
   if an outage alert had been sent.
2. Open orders are reconciled: fills that happened meanwhile are booked once,
   and an ambiguous order is resolved by client order id.
3. Held positions are compared with the broker. A vanished position is
   flagged, never written off (D1-B).
4. Entries resume only when both steps succeed in the same cycle. Otherwise
   the reason reads "broker reconciliation pending (since: ...)".
5. If the market is closed, reconciliation runs at once, so the weekend
   status is current.

**Internal fault:**

- Status FAULT with the error. The traceback is printed once per distinct
  error.
- Retries back off up to 600 s, and liveness is not refreshed.
- If the fault persists, the watchdog exits the process after 30 min with
  code 3. The process restarts and reconciles.
- 3 such exits that end within 6 h → SAFE MODE. 5 → no more exits; the alert
  says the strategy is unmanaged.

**Rate limit:**

- A 429 pauses every thread using that key: the Retry-After value, capped
  at 300 s; otherwise 60/120/240/300 s.
- Waiting threads keep their heartbeat fresh and stop immediately on
  shutdown.

**SIGTERM** (`docker compose stop`): every wait wakes up. A cycle stops
between tickers, never mid-order. Threads get 45 s, and the run is recorded
as clean.

To watch it happen, run `python -m tools.outage_simulation --scenario week`.
It prints the status timeline of a simulated week with five interruptions.

---

## 10. Exact commands for physical Acer V7 validation

Run these on the Acer as the owner. Stop at the first failure and keep the
output. They use the **paper** account in `.env`, never live, and only step 6
uses it at all. The steps share the shell variables `EXPECTED` (step 0) and
`STAMP` (step 1). Run them in one shell session, or set both again before
continuing.

There are two phases:

- **Staging (steps 0–5).** Nothing that runs changes.
  - The reviewed code goes into a separate worktree and is built under its
    own image tag, `singhquant:staged`.
  - The tests, the simulations and an upgrade rehearsal run in that image
    without network and without `.env`. The rehearsal uses an independent
    copy of the database.
  - Untouched: the live checkout, the `singhquant:local` image, the running
    bots, the manually started dashboard and `./database`.
  - Staging never starts `run.py` or the compose stack, so it can never
    become a second trading writer.
- **Activation (step 6).** Gated. It:
  - stops every writer and the old dashboard;
  - takes the final schema-1 backup;
  - switches the live checkout to the reviewed commit and runs the image
    that was tested;
  - migrates and starts.

**0. Identify the reviewed revision, the live database and what is running.**
Use the full 40-character commit ID that was reviewed, never a branch name: a
branch can move after the review.

```bash
cd ~/SinghQuant                                   # the LIVE checkout; adjust to the real path
EXPECTED=0000000000000000000000000000000000000000 # replace with the full commit ID that was reviewed and approved
uname -m                                          # expect x86_64 on the Acer V7
docker version --format '{{.Server.Version}} {{.Server.Arch}}'
git status --short                                # must be empty
git rev-parse HEAD | tee ~/singhquant-pre-fourth-pass-commit.txt
git fetch origin claude/independent-review-fixes
git cat-file -t "$EXPECTED"                       # must print: commit
git merge-base --is-ancestor "$EXPECTED" FETCH_HEAD && echo "OK: the reviewed commit is on claude/independent-review-fixes"
ls -la database/trades.db                         # the live database
docker ps --format '{{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
pgrep -af 'run.py|streamlit' || echo "no SinghQuant process outside containers"
sudo ss -ltnp | grep ':8501 ' || echo "nothing listens on 8501"
```

Write down three things:
- every process or container that writes the database (`trading_bots`, or a
  `run.py` started by hand);
- how each was started;
- what holds port 8501. The older dashboard was started by hand, bound to
  127.0.0.1:8501. If `ss` names `docker-proxy`, it runs in a container:
  `docker ps --filter publish=8501`. A `0.0.0.0:8501` or `[::]:8501` entry
  means a dashboard is exposed on every interface (the old compose file
  publishes `8501:8501`). Record it; step 6 stops it.

This section assumes the Phase 2 layout: every writer uses
`./database/trades.db`. If any writer uses another file, such as
`./trades.db`, stop here and do the one-time cutover in `docs/DEPLOYMENT.md`
first. This section does not replace it.

**1. Back up the live database and keep a verified copy.** This is safe while
the bots run, because it uses SQLite's backup API. It writes a
self-contained file, runs `integrity_check` on it and prints its SHA-256.

```bash
STAMP=$(date +%F-%H%M)
docker compose exec trading_bots python -m tools.db_maintenance backup /app/database/backups/pre-fourth-pass-$STAMP.db
```

If the bots do not run under compose, use this instead. It is an explicit
command, so it does not migrate:

```bash
docker compose run --rm --no-deps migrate python -m tools.db_maintenance backup /app/database/backups/pre-fourth-pass-$STAMP.db
```

Keep a read-only copy outside `./database`. Nothing in this procedure mounts
it or writes to it:

```bash
mkdir -p ~/singhquant-backups
cp database/backups/pre-fourth-pass-$STAMP.db ~/singhquant-backups/
sha256sum database/backups/pre-fourth-pass-$STAMP.db ~/singhquant-backups/pre-fourth-pass-$STAMP.db \
  | tee ~/singhquant-backups/pre-fourth-pass-$STAMP.sha256         # both hashes must equal the one the backup printed
chmod a-w ~/singhquant-backups/pre-fourth-pass-$STAMP.db
python3 -c "import sqlite3,sys; c=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro', uri=True); print(c.execute('PRAGMA quick_check').fetchone()[0], 'schema', c.execute('PRAGMA user_version').fetchone()[0])" \
  ~/singhquant-backups/pre-fourth-pass-$STAMP.db                   # must print: ok schema 1
```

**2. Stage the reviewed code and build it under its own tag.** This needs
download.pytorch.org for the RL build.

```bash
git worktree add --detach ~/singhquant-staging "$EXPECTED"
cd ~/singhquant-staging
test "$(git rev-parse HEAD)" = "$EXPECTED" && echo "OK: staging worktree is at the reviewed commit"
git status --short                                # must be empty
docker build -t singhquant:staged .
docker image inspect singhquant:staged --format '{{.Id}} {{.Architecture}}'
cd ~/SinghQuant
```

Never run `docker compose` in the staging worktree. Its compose file names the
image `singhquant:local`, so a build or start there would replace the image
the running stack restarts from. It would also start a second writer.

**3. Run the test suite inside the staged image, without network:**

```bash
docker run --rm --network none singhquant:staged python -m pytest tests/ -q -p no:cacheprovider
```

Expected results:
- At `0ea5f1b`: `437 passed, 1 skipped`. The skip is
  `test_infra_compose.py`, "not a git checkout".
- At the tip of `claude/independent-review-fixes`: `649 passed, 1 skipped`.
  That tip includes the independent-review fixes, owner policies P-8 and P-9
  and the P-8 follow-up. The count is inferred from the pinned venv
  (650 passed) and has not yet been observed in an image.

Anything else is a finding: keep the output.

**4. Smoke test and the six outage simulations in the staged image, without
network:**

```bash
docker run --rm --network none singhquant:staged python -m tools.smoke_imports --require-rl
for strategy in stable risky1; do
  for scenario in dec18 week flapping; do
    docker run --rm --network none singhquant:staged \
      python -m tools.outage_simulation --strategy "$strategy" --scenario "$scenario" \
      || { echo "FAILED: $strategy $scenario"; break 2; }
  done
done
```

Each must end with `RESULT: PASS` (exit code 0).

**5. Rehearse the upgrade on an independent copy.** During staging the staged
image never mounts `./database` or `~/singhquant-backups`. Make two copies of
the verified backup in their own directory: one to upgrade, one to compare
against.

```bash
mkdir ~/singhquant-rehearsal                      # must not exist yet
cp ~/singhquant-backups/pre-fourth-pass-$STAMP.db ~/singhquant-rehearsal/trades.db
cp ~/singhquant-backups/pre-fourth-pass-$STAMP.db ~/singhquant-rehearsal/v1-reference.db
chmod u+w ~/singhquant-rehearsal/*.db
rehearse() { docker run --rm -i --network none -v "$HOME/singhquant-rehearsal:/app/database" \
  -e SINGHQUANT_DB_PATH=/app/database/trades.db singhquant:staged "$@"; }
rehearse python -m tools.db_maintenance check --db /app/database/trades.db     # schema 1 (code expects 2): expected
rehearse python -m tools.db_maintenance migrate --db /app/database/trades.db   # migrated /app/database/trades.db to schema 2
rehearse python -m tools.db_maintenance migrate --db /app/database/trades.db   # prints the same line; the comparison below shows it changed nothing
rehearse python -m tools.db_maintenance check --db /app/database/trades.db     # schema 2 (code expects 2), quick_check ok
rehearse python - <<'EOF'
import sqlite3
old = sqlite3.connect("file:/app/database/v1-reference.db?mode=ro", uri=True)
new = sqlite3.connect("file:/app/database/trades.db?mode=ro", uri=True)
def tables(c):
    return {n: s for n, s in c.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
before, after = tables(old), tables(new)
rows = lambda c, t: c.execute(f'SELECT * FROM "{t}" ORDER BY rowid').fetchall()
print("tables compared:", len(before))
print("definition changed:", [t for t in before if before[t] != after.get(t)] or "none")
print("rows changed:", [t for t in before if t in after and rows(old, t) != rows(new, t)] or "none")
print("added:", sorted(set(after) - set(before)))
print("schema", old.execute("PRAGMA user_version").fetchone()[0], "->", new.execute("PRAGMA user_version").fetchone()[0])
EOF
rehearse python -m tools.reconcile_order disputes  # must print: No open fill disputes.
```

What must hold:
- `definition changed: none`;
- `rows changed: none`;
- `added: ['fill_dispute_evidence', 'fill_disputes']`;
- `schema 1 -> 2`.

Then delete `~/singhquant-rehearsal`. It is a copy and is never used for
trading.

**6. Activate: stop every writer, back up, switch, migrate, start.**

> **Gated: run this step only when BOTH conditions hold.**
>
> 1. **Owner approval.** The owner has explicitly approved starting the
>    trading services on this host, after reviewing commit `$EXPECTED`.
> 2. **Physical-host validation.** Steps 0 to 5 passed on this host:
>    - the revision is verified;
>    - the schema-1 backup is taken and verified;
>    - the staged image is built;
>    - the full suite passes inside it without network;
>    - the smoke test and the six outage simulations pass;
>    - the rehearsal on the copy left every historical row and table
>      definition unchanged.
>
> `docker compose up -d` starts the trading services: it is not a test. There
> must never be a second writer on the same Alpaca account or database.
> Stop every bot on this host, and on any other host (Azure, a future
> Oracle), before starting this one.
>
> Policy P-9 is implemented. The compose file publishes the dashboard on the
> host's loopback interface only (`127.0.0.1:8501:8501`). Reach it with the
> SSH tunnel or Tailscale steps in `docs/REMOTE_ACCESS.md`. Never change the
> mapping to another interface or port to get around a busy port.

Stop every writer and the old dashboard, then confirm that none is left. Use
the list from step 0.

```bash
cd ~/SinghQuant                                   # the LIVE checkout
docker compose down                               # the old stack, if it runs under compose (clean SIGTERM stop)
# Stop each bot or dashboard started by hand the way it was started:
# its terminal, its tmux or screen session, or its service.
docker ps --format '{{.Names}}\t{{.Image}}\t{{.Ports}}'           # no SinghQuant container may remain
pgrep -af 'run.py|streamlit' || echo "no SinghQuant process outside containers"
sudo ss -ltnp | grep ':8501 ' || echo "8501 is free"
```

Port 8501 must now be free. If the older manually started dashboard still
holds 127.0.0.1:8501:
1. Identify it.
   - If `ss` names `docker-proxy`, it is a container: run
     `docker ps --filter publish=8501`, then `docker stop` that container.
   - Otherwise it is a host process. Check it with
     `ps -o pid,user,lstart,cmd -p PID`, using the PID that `ss` printed.
     Stop it the way it was started, or with `kill PID` (SIGTERM).
2. Run `sudo ss -ltnp | grep ':8501 '` again and confirm it prints nothing.

Do not leave the old dashboard running beside the new stack. It is old code
reading a database that is about to be upgraded, it holds the port the
compose dashboard needs, and a dashboard started from this checkout would
also be running files that change under it at `git checkout`.

If `docker compose up -d` has already run while the port was taken:
- the `dashboard` container fails with a bind error ("port is already
  allocated" or "address already in use");
- `migrate` and `trading_bots` start anyway.

In that case, stop the old dashboard as above, then run
`docker compose up -d --no-build dashboard`. Never publish the dashboard on
another port or interface instead.

Take the final schema-1 backup with every writer stopped. This is the
rollback point (§13). `tools.db_maintenance` never migrates, so the database
and this backup stay at schema 1.

```bash
STAMP2=$(date +%F-%H%M)
docker run --rm --network none -v "$PWD/database:/app/database" -e SINGHQUANT_DB_PATH=/app/database/trades.db \
  singhquant:staged python -m tools.db_maintenance backup /app/database/backups/pre-activation-$STAMP2.db
cp database/backups/pre-activation-$STAMP2.db ~/singhquant-backups/
sha256sum database/backups/pre-activation-$STAMP2.db ~/singhquant-backups/pre-activation-$STAMP2.db \
  | tee ~/singhquant-backups/pre-activation-$STAMP2.sha256
chmod a-w ~/singhquant-backups/pre-activation-$STAMP2.db
python3 -c "import sqlite3,sys; c=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro', uri=True); print(c.execute('PRAGMA quick_check').fetchone()[0], 'schema', c.execute('PRAGMA user_version').fetchone()[0])" \
  ~/singhquant-backups/pre-activation-$STAMP2.db                   # must print: ok schema 1
```

Switch to exactly what was tested, then migrate and start:

```bash
docker image inspect singhquant:local >/dev/null 2>&1 && docker tag singhquant:local singhquant:pre-fourth-pass   # keep the old image for §13
git checkout --detach "$EXPECTED"
test "$(git rev-parse HEAD)" = "$EXPECTED" && echo "OK: live checkout is at the reviewed commit"
docker tag singhquant:staged singhquant:local     # the image tested in steps 3-5; no rebuild
docker compose run --rm --no-deps migrate          # migrated /app/database/trades.db to schema 2
docker compose run --rm --no-deps migrate python -m tools.db_maintenance check   # schema 2 (code expects 2), quick_check ok
docker compose up -d --no-build
docker compose port dashboard 8501                 # must print 127.0.0.1:8501
sudo ss -ltnp | grep ':8501 '                      # only 127.0.0.1:8501, owned by docker-proxy; stop everything if 0.0.0.0 or [::] appears
docker compose ps
docker compose logs --since 10m trading_bots | grep -E "startup reconciliation complete|loaded and verified|UNAVAILABLE|INTERNAL FAULT|Traceback"
docker compose exec trading_bots python -m tools.healthcheck report
docker compose exec trading_bots python -m tools.reconcile_order
docker compose exec trading_bots python -m tools.reconcile_position
docker compose exec trading_bots python -m tools.safe_mode status
```

Keep the staging worktree until the supervised session has passed, then
remove it with `git worktree remove ~/singhquant-staging`.

Then run the database checks in §12 and compare them with the Alpaca paper
dashboard.

**7. Supervised first session.** Watch at least one full market session:

```bash
docker compose logs -f trading_bots
```

Every 30 minutes, run:

```bash
docker compose exec trading_bots python -m tools.healthcheck report
docker inspect -f 'status={{.State.Status}} restarts={{.RestartCount}} health={{.State.Health.Status}}' "$(docker compose ps -q trading_bots)"
```

Pass criteria:

- `restarts` stays constant;
- health is `healthy`;
- no `INTERNAL FAULT`, `Traceback` or `STRATEGY THREAD FAILED` lines;
- at most occasional `rate_limited` lines; record their host.

Then perform the network drill in §11.2.

---

## 11. Exact commands for an isolated network-outage simulation

### 11.1 Fully isolated (no credentials, no network, temporary database)

From the repository root, on any machine:

```bash
python -m tools.outage_simulation --list
python -m tools.outage_simulation --scenario dec18
python -m tools.outage_simulation --scenario 24h --json /tmp/sq-24h.json
python -m tools.outage_simulation --scenario week --show-log 40
python -m tools.outage_simulation --broker-down 1:5 --data-down 0.5:3 --hours 8
python -m tools.outage_simulation --both-down 0.2:30 --strategy risky1 --keep-db /tmp/sq-sim.db
```

What the tool does:

- It refuses every non-loopback connection and removes proxy variables.
- It sets placeholder keys and uses a temporary database. `--keep-db` must
  name a file that does not exist yet.
- It runs the real loop and watchdog against fakes seeded with the six
  December 18 positions.
- It exits 0 only if all of these hold:
  - the watchdog never fired;
  - liveness stayed under one third of the hang limit;
  - no order was sent while the broker was unreachable;
  - positions are intact;
  - no discrepancy was flagged.

The same commands work inside the image:

```bash
docker run --rm --network none singhquant:local python -m tools.outage_simulation --scenario dec18
```

### 11.2 Physical drill on the Acer (paper account, supervised)

This cuts the running container off the network for 45 minutes, which is
longer than the 30-minute watchdog limit. Run it **during market hours**: a
market-closed sleep does not call the broker. Use a time when an
interruption of paper trading is acceptable. `docker compose exec` still
works while the container has no network.

```bash
CID=$(docker compose ps -q trading_bots)
NET=$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$CID" | awk '{print $1}')
echo "container=$CID network=$NET"
docker inspect -f 'restarts_before={{.RestartCount}}' "$CID"
START=$(date -u +%Y-%m-%dT%H:%M:%S); echo "outage start $START"
docker network disconnect "$NET" "$CID"
```

During the outage, every 5 minutes:

```bash
docker compose exec trading_bots python -m tools.healthcheck report
docker inspect -f 'status={{.State.Status}} restarts={{.RestartCount}} health={{.State.Health.Status}}' "$CID"
```

After at least 45 minutes:

```bash
docker network connect "$NET" "$CID"
END=$(date -u +%Y-%m-%dT%H:%M:%S); echo "outage end $END"
sleep 420
docker compose logs --since 60m trading_bots | grep -E "UNAVAILABLE|still unavailable|OUTAGE|RECOVERED|reconciliation|INTERNAL FAULT|STRATEGY THREAD FAILED|Traceback"
docker compose exec trading_bots python -m tools.healthcheck report
docker inspect -f 'restarts_after={{.RestartCount}}' "$CID"
```

Then check that no order was recorded during the outage. Use the two times
printed above:

```bash
docker compose exec -T trading_bots python - "$START" "$END" <<'EOF'
import os, sqlite3, sys
c = sqlite3.connect(f"file:{os.environ['SINGHQUANT_DB_PATH']}?mode=ro", uri=True)
rows = c.execute("SELECT strategy, symbol, side, status, submitted_at FROM orders "
                 "WHERE submitted_at >= ? AND submitted_at < ? ORDER BY submitted_at", (sys.argv[1], sys.argv[2])).fetchall()
print("orders during outage:", rows or "none")
EOF
```

Pass criteria:

- `restarts_after` equals `restarts_before`.
- Health stays `healthy` throughout.
- The status is DEGRADED, with a reason naming the broker and network.
- No orders were recorded during the outage.
- After reconnection, "RECOVERED" appears, followed by "reconciliation
  complete". Status returns to RUNNING and ready within about 5 minutes (the
  maximum backoff).
- §12 shows ledger and broker positions equal.

Optional rehearsal of the old failure mode: with the image of the previous
commit, the same drill ends in a watchdog exit (exit 3) after about 30
minutes. Run it only if you want the comparison.

---

## 12. Database verification and reconciliation procedures

All of these are read-only unless `--confirm` is given:

```bash
docker compose exec trading_bots python -m tools.db_maintenance check        # quick_check + schema version
docker compose exec trading_bots python -m tools.healthcheck report          # alive / ready / degraded / fault
docker compose exec trading_bots python -m tools.reconcile_order             # open orders, age, why open
docker compose exec trading_bots python -m tools.reconcile_position          # flagged discrepancies
docker compose exec trading_bots python -m tools.safe_mode status
```

Ledger positions, strategy state and recent process runs, compared with the
Alpaca paper dashboard (Positions tab, quantities summed across strategies):

```bash
docker compose exec -T trading_bots python - <<'EOF'
import os, sqlite3
c = sqlite3.connect(f"file:{os.environ['SINGHQUANT_DB_PATH']}?mode=ro", uri=True)
print("per-symbol ledger totals (compare with the broker):")
for r in c.execute("SELECT symbol, ROUND(SUM(qty), 6), GROUP_CONCAT(strategy || '=' || qty) FROM positions "
                   "WHERE qty > 0 GROUP BY symbol ORDER BY symbol"):
    print("  ", r)
print("strategy state:")
for r in c.execute("SELECT strategy, cash_budget, peak_equity, last_equity, critical_streak, halted FROM strategy_state"):
    print("  ", r)
print("open orders:")
for r in c.execute("SELECT id, strategy, symbol, side, requested_qty, filled_qty, status, submitted_at FROM orders "
                   "WHERE LOWER(status) NOT IN ('filled','canceled','cancelled','expired','rejected','replaced',"
                   "'unknown_at_broker','reconcile_error','unresolved_stale','released_manual') "
                   "ORDER BY id"):
    print("  ", r)
print("last process runs:")
for r in c.execute("SELECT started_at, ended_at, end_reason FROM process_runs ORDER BY id DESC LIMIT 8"):
    print("  ", r)
EOF
```

Expected after a healthy run:

- every per-symbol total equals the broker quantity;
- no open orders, or only orders a few seconds old;
- `halted` 0 unless the kill switch fired;
- no `watchdog_exit` rows since the deployment.

To resolve problems:

- **An order whose outcome the engine cannot establish:**
  `ORDER OUTCOME UNKNOWN` alert; it blocks entries and keeps its reservation.
  1. Check the Alpaca dashboard (Orders, search by the client order id shown
     by `tools.reconcile_order`).
  2. If the broker shows it finished with exactly the booked filled quantity,
     release it:
     ```bash
     docker compose exec trading_bots python -m tools.reconcile_order release ORDER_ID --broker-filled-qty QTY --note "who/why" --confirm
     ```
  3. If the broker shows **more** filled than booked, do not release. The
     engine books it on the next successful lookup.
- **A disputed fill** (`inconsistent_fill`, policy P-8): the broker's report
  contradicts what is booked. You see `FILL DISPUTE #N` in
  `tools.reconcile_order` and a `FILL DISPUTE UNRESOLVED` alert after 1 h.
  - The engine ends the dispute by itself only when a **final** broker report
    agrees with the ledger. A working or unrecognised report never ends it.
  - Otherwise follow `docs/DEPLOYMENT.md`, "Resolving a disputed fill":
    `tools.reconcile_order disputes`, then
    `resolve ... --operator ... --note ...` as a dry run, then with
    `--confirm`.
  - A release is always refused for a disputed order.
- **A vanished position:** `LEDGER DISCREPANCY`. Follow `docs/DEPLOYMENT.md`
  and `tools/reconcile_position.py` (write-off or clear, on `--confirm`
  only).
- **SAFE MODE:** find the cause in the logs and `process_runs` first, then
  run:
  ```bash
  python -m tools.safe_mode clear --note "..." --confirm
  ```

Before any manual write: either stop the bots (`docker compose stop
trading_bots`), or make sure the strategy is not mid-reconciliation (SAFE
MODE, or market closed).

---

## 13. Rollback instructions

The fourth pass itself did not change the schema. Owner policy P-8 did. On
`claude/independent-review-fixes`, `SCHEMA_VERSION` is **2**: two new tables
(`fill_disputes`, `fill_dispute_evidence`) and their indexes, created by the
`migrate` service in one transaction. No existing column or row is changed.

**What this means for a rollback:**
- Code with schema version 1 refuses a version-2 database with `SchemaTooNew`
  and does not start. That covers the Acer's current commit (based on
  `acer-integration-fixes`) and the fourth-pass tip `0ea5f1b`.
- There is no down-migration. Dropping the two tables would destroy the audit
  record of every fill dispute, so it is deliberately not provided.
- Rolling back the code therefore means restoring a schema-1 backup. Use
  the final one, `pre-activation-…`, taken in §10 step 6 after every writer
  stopped and immediately before the migration. The step-1 backup is older:
  use it only if the step-6 backup is missing or fails its check.
- The live migration happens in §10 step 6, at the explicit
  `docker compose run --rm --no-deps migrate`, and again (a no-op) when
  `docker compose up -d` runs the `migrate` service. The step-5 rehearsal
  migrates only its own copy. A migration also happens when anything from this branch
  imports `core.logger` without `SINGHQUANT_NO_AUTO_MIGRATE=1`, for example
  `tools.reconcile_order` or `tools.reconcile_position`. Take the backup
  before running any of them against the live database.

Prefer fixing forward on this branch when the problem allows it.

To roll back:

```bash
docker compose down                                    # clean SIGTERM stop of every service
docker compose run --rm --no-deps migrate python -m tools.db_maintenance checkpoint   # must print busy=0
mv database/trades.db database/trades.db.after-fourth-pass
rm -f database/trades.db-wal database/trades.db-shm
cp ~/singhquant-backups/pre-activation-YYYY-MM-DD-HHMM.db database/trades.db
chmod u+w database/trades.db
sha256sum database/trades.db                           # must match ~/singhquant-backups/pre-activation-YYYY-MM-DD-HHMM.sha256
git checkout --detach "$(cat ~/singhquant-pre-fourth-pass-commit.txt)"
docker tag singhquant:pre-fourth-pass singhquant:local # the old image kept in §10 step 6; only if that tag is missing: docker compose build
docker compose up -d --no-build trading_bots           # starts migrate, then the bots; NOT the old compose dashboard
```

Run the checkpoint before `git checkout` and before the image is switched
back: only the new image understands version 2.

Never run a plain `docker compose up -d` on the old commit. The compose
file of `acer-integration-fixes` publishes the dashboard as `8501:8501`, on
every interface, which policy P-9 forbids. Start the old dashboard only the
way it ran before the upgrade, bound to 127.0.0.1:8501, and check that with
`sudo ss -ltnp | grep ':8501 '`.

If the old bots ran outside compose before the upgrade, restart them the way
they were started, instead of the last command. Start only one writer.

`database/trades.db.after-fourth-pass` keeps everything recorded after the
backup:
- orders and fills;
- ledger events;
- fill disputes with their evidence and resolutions.

The restored ledger knows none of it. Before the old code trades, compare it
with the broker (§12) and correct it with `tools/reconcile_position.py`.
Never copy rows from the newer file into the older one by hand.

Rolling back reintroduces the December 18 failure mode (a long outage ends
in watchdog exits) and every issue fixed on this branch.

---

## 14. Remaining ARM64 validation requirements

Nothing in this pass ran on ARM64. Before moving to Oracle Ampere:

1. Build the real image natively on arm64, either in the repository's
   `ubuntu-24.04-arm` CI job or on the host. Use `docker compose build`,
   whose Dockerfile runs `setup.sh --pinned --with-rl` and
   `smoke_imports --require-rl`.
2. Confirm that the CPU torch wheel for aarch64 resolves from
   download.pytorch.org.
3. Inside the arm64 image, run each of these with `--network none`:
   - `python -m pytest tests/ -q -p no:cacheprovider` (expect `437 passed, 1
     skipped`);
   - `python -m tools.outage_simulation --scenario week`;
   - `python -m tools.outage_simulation --scenario dec18`.
4. Repeat the §11.2 network drill on the Oracle host.
5. Follow `docs/ARM64_VALIDATION.md` for wheel coverage (xgboost, numpy,
   scipy) and the CI evidence. The fourth pass added no new dependency.

---

## 15. Remaining Alpaca paper validation requirements

Everything broker-related here used `FakeAlpaca` or a local HTTP server. On
the real paper account, confirm the following:

1. **Timeouts:** `harden_client` installs on the real REST client (the bot
   refuses to start if it cannot). A first-cycle log shows no SDK retry
   sleeps.
2. **Order lifecycle:** real `client_order_id` lookups, the not-found code
   40410000, and the partial-fill progression of fractional orders (the
   cumulative `filled_qty` / `filled_avg_price` behaviour the incremental
   formula assumes).
3. **Rate limits:** the real limits for the key in use. Set
   `SINGHQUANT_POLYGON_REQUESTS_PER_MINUTE` and
   `SINGHQUANT_ALPACA_REQUESTS_PER_MINUTE` if they differ from 5 and 150.
   Record the host of any 429; this resolves the open December 18 hypothesis.
4. **The §11.2 outage drill** against the real endpoints, including DNS
   failure, and including recovery after the close.
5. **Kill-switch path:** the follow-up liquidation is exercised only by
   tests. It does not cancel open buy orders (M-4). Do not trigger it on
   purpose with real positions unless that is planned.
6. **Discord** (if configured): one alert reaches the channel, and no webhook
   URL appears in `docker compose logs`.

---

## 16. Readiness assessment for an unattended seven-day paper test

**Not yet. Insufficient evidence.**

What now supports it:

- The December 18 mechanism is understood and corrected.
- A simulated week with five interruptions, a 24-hour outage, flapping, and
  every single-service failure pass with no watchdog exit, no blind order,
  intact positions and bounded logs.
- Faults, hangs, dead threads, crash loops and SIGTERM still behave as
  intended.
- Fills, idempotence and order ambiguity are covered by regression tests.

What is missing before leaving it unattended for seven days:

1. The real image (`--with-rl`) built and tested on the Acer (§10 steps 2–4).
2. At least one **supervised** paper session on this branch, with no
   restarts, faults or unexplained 429s (§10 step 7).
3. The physical network drill (§11.2) passing on the Acer.
4. The real rate limits confirmed for the keys in use (§15.3).
5. A decision on the open policies P-1 to P-7 (audit §15.5). The defaults are
   conservative.
6. An agreed monitoring path for a week alone: Discord alerts configured and
   tested, or a daily check of `tools.healthcheck report`. A DEGRADED broker
   cannot manage positions, so a multi-hour outage during market hours still
   needs a human to know about it.

Once 1–4 pass and 5–6 are settled, a seven-day unattended paper test is
reasonable. Its exit criteria:

- no watchdog exits;
- ledger equal to the broker every day (§12);
- every outage recovered by itself;
- no unresolved order older than an hour.
