# Deployment and database cutover runbook

This is the one-time move from the old layout (`main`: `./trades.db` bind-mounted
as a single file, models inside the container) to the Phase 2 layout
(`./database/` and `./model_artifacts/` host directories, one-shot `migrate`
service, read-only dashboard).

**Nothing in this document has been executed by the authors.** It is written
for a human operator on the Oracle host. Read it to the end before starting.

## Why the order matters

* With the old single-file mount, SQLite's write-ahead log (`trades.db-wal`)
  lives **inside the old bot container**, not on the host. Committed trades
  that were never checkpointed exist only there. `docker compose down`, or
  `up` with the new compose file (which recreates the containers), deletes it.
* The old code ignores SIGTERM, so `docker compose stop` force-kills it after
  10 s. SQLite is crash-safe, so this loses nothing, **provided the log is
  copied out of the stopped container before the container is removed.**
* The final copy is taken only after **every writer is stopped and verified
  stopped**, using SQLite's backup API on copies (`tools/db_maintenance.py
  cutover-import`), with `integrity_check` and per-table row counts verified.
  The original files are never opened for writing.

## 0. Before you start

- [ ] Pick a window when US equity markets are closed (e.g. a weekend). risky2
      (crypto, 24/7) is disabled in `core/config.py`; keep it disabled.
- [ ] In the Alpaca paper dashboard, write down every open position and open
      order. You will compare against these after the cutover.
- [ ] Decide what happens to positions the old bots hold (the new ledger starts
      empty and does **not** manage positions it does not own):
      **(a)** close them in the Alpaca UI before step 2, or
      **(b)** adopt them on the first start (step 7). Each symbol is assigned to
      the strategy whose universe contains it.
- [ ] `docker compose version` works and there is at least 5 GB free (`df -h`).
- [ ] Note the current commit: `git rev-parse HEAD > ~/singhquant-pre-cutover-commit.txt`.

Run every command from the repository directory on the host.

## 1. Copy what is needed out of the RUNNING old stack (read-only)

```bash
mkdir -p cutover/old_models
docker compose cp trading_bots:/app/models/. cutover/old_models/     # .pkl / .zip model files
ls -la cutover/old_models
```

## 2. Stop ALL writers and verify

Still on the **old** checkout (the old compose file defines the old services):

```bash
docker compose stop              # NOT `down`: the stopped containers keep their filesystem (and the WAL)
docker compose ps -a             # trading_bots and dashboard must both show "Exited"
docker ps --format '{{.Names}}'  # nothing from this project may be running
sudo fuser -v trades.db || echo "no host process has trades.db open"
```

Also stop anything else that could open `trades.db` (cron jobs, a `python`
shell, a local dashboard). Do not continue while anything is running.

## 3. Collect the database and the old containers' logs

```bash
BOTS=$(docker compose ps -a -q trading_bots)
DASH=$(docker compose ps -a -q dashboard)
docker cp "$BOTS:/app/trades.db-wal" cutover/bots.trades.db-wal  || echo "bots: no WAL file (already checkpointed)"
docker cp "$DASH:/app/trades.db-wal" cutover/dash.trades.db-wal  || echo "dashboard: no WAL file"
ls -la cutover/
cp -p trades.db cutover/trades.db.orig
sha256sum cutover/trades.db.orig cutover/*.trades.db-wal 2>/dev/null | tee cutover/SHA256SUMS
```

**Stop here if `cutover/dash.trades.db-wal` exists and is larger than 0
bytes.** The dashboard should never have written; two non-empty logs cannot
both be applied. Restart the old stack (`docker compose start`) and investigate
before trying again.

## 4. Switch code and build (no container is started)

```bash
git fetch origin
git checkout claude-infrastructure        # or main, once this work is merged
docker compose build                      # the build runs tools/smoke_imports.py and fails on a broken image
```

## 5. Import the database

```bash
mkdir -p database
docker compose run --rm --no-deps -v "$PWD/cutover:/cutover:ro" migrate \
  python -m tools.db_maintenance cutover-import \
    --db /cutover/trades.db.orig --wal /cutover/bots.trades.db-wal --dest /app/database/trades.db
# (omit --wal if step 3 found no bots WAL file)
docker compose run --rm --no-deps migrate                                  # schema migration (transactional)
docker compose run --rm --no-deps migrate python -m tools.db_maintenance check
```

`cutover-import` prints the row count of every table and refuses to overwrite
an existing destination. `check` must report `quick_check ok` and
`schema 2 (code expects 2)`.

Schema version 2 (owner policy P-8) adds two tables, `fill_disputes` and
`fill_dispute_evidence`, and their indexes. It changes no existing column or
row, and the migration runs in one transaction. Code older than version 2 (the
fourth-pass branch, `acer-integration-fixes`) refuses a version-2 database
with `SchemaTooNew`. See "Rollback". Importing `core.logger` from this code
without `SINGHQUANT_NO_AUTO_MIGRATE=1` (for example
`python -m tools.reconcile_order` or `tools.reconcile_position`) also
migrates the database it opens, so take the backup first.

## 6. Register the models

The bots open **no new positions** until every model they need is listed in
`model_artifacts/manifest.json` with a matching SHA-256. Register the models
you copied in step 1. Each register command is a dry run until `--confirm`.

```bash
mkdir -p model_artifacts
for NAME in stable_model.pkl risky1_model.pkl; do
  docker compose run --rm --no-deps -v "$PWD/cutover:/cutover:ro" trading_bots \
    python -m tools.model_manifest register "$NAME" --file "/cutover/old_models/$NAME" \
      --version "prod-legacy-$(date +%Y%m%d)" --note "copied from the old container by <your name>"
done
# if both validate, repeat the loop with --confirm appended, then:
docker compose run --rm --no-deps trading_bots python -m tools.model_manifest status    # exit 0 = ready
```

A model that fails validation (for example the wrong feature width) must not be
registered. Its strategy then runs **degraded**: no new entries, existing
positions still managed, with an alert every 6 hours, until a retrained model
is published.

## 7. Start

If you chose **(b) adopt** in step 0, add `SINGHQUANT_ADOPT_BROKER_POSITIONS=1`
to `.env` for this first start only.

```bash
docker compose up -d          # migrate runs first; bots and dashboard start only if it succeeds
docker compose port dashboard 8501    # must print 127.0.0.1:8501 (policy P-9)
docker compose ps             # migrate: Exited (0); trading_bots/dashboard: Up, then (healthy) after start_period
docker compose logs -f trading_bots   # look for "startup reconciliation complete" and "[models] ... loaded and verified"
```

Then, within the first cycle:

```bash
docker compose exec trading_bots python -m tools.healthcheck report       # alive / ready / degraded per strategy
docker compose exec trading_bots python -m tools.reconcile_position       # ledger discrepancies (should be none)
docker compose exec trading_bots python -m tools.safe_mode status
ls -la database/                                                              # trades.db, trades.db-wal, trades.db-shm together
```

Open the dashboard through an SSH tunnel or Tailscale
([REMOTE_ACCESS.md](REMOTE_ACCESS.md)). It is published on the host's loopback
interface only; never open port 8501 in a firewall, router or cloud security rule.

Compare positions and orders with the notes from step 0. If you used adopt,
remove the flag from `.env` and run `docker compose up -d trading_bots`.

## 8. Afterwards

* Keep `cutover/` and the old images (`docker image ls`) for at least two weeks.
* Online backup at any time (safe while the bots run; uses the backup API):
  `docker compose exec trading_bots python -m tools.db_maintenance backup /app/database/backups/trades-$(date +%F).db`
* Stop: `docker compose stop` sends SIGTERM. The bots finish their current
  step and exit within the 60 s grace period, recorded as a clean stop.

## Rollback

1. `docker compose down` (new stack; a clean SIGTERM stop).
2. With everything stopped: `docker compose run --rm --no-deps migrate python -m tools.db_maintenance checkpoint` (must print `busy=0`).
3. Choose the database to return to:
   * **Keep post-cutover history:**
     `docker compose run --rm --no-deps -v "$PWD:/host" migrate python -m tools.db_maintenance backup /host/trades.db.rollback`.
     The schema changes are additive. `main` does not check the schema version and reads this file.
     A commit with schema version 1 (the fourth-pass branch, `acer-integration-fixes`) refuses it with
     `SchemaTooNew`: to return to one of those, use the pre-cutover option below or the backup taken before
     the version-2 migration. There is no down-migration: dropping the dispute tables would destroy the
     audit record of every fill dispute.
   * **Exactly the pre-cutover state:** rebuild a single self-contained file from the saved pair
     (the old single-file mount cannot see a separate host-side `-wal` file):
     `docker compose run --rm --no-deps -v "$PWD/cutover:/cutover:ro" -v "$PWD:/host" migrate python -m tools.db_maintenance cutover-import --db /cutover/trades.db.orig --wal /cutover/bots.trades.db-wal --dest /host/trades.db.rollback`
4. `mv trades.db trades.db.cutover-original && mv trades.db.rollback trades.db`. The result is one file with no `-wal`, which is what the old single-file mount needs.
5. `git checkout "$(cat ~/singhquant-pre-cutover-commit.txt)" && docker compose up -d`.

Rolling back to `main` brings back every issue fixed since (live-endpoint
flag, cross-strategy liquidation, unenforced budgets, ...).

## Operating notes

| Situation | What you see | What to do |
|---|---|---|
| Model missing or invalid | dashboard "Degraded: no new entries", `MODEL UNAVAILABLE` alert every 6 h | publish or register the model (`tools/model_manifest.py`) |
| Broker unreachable (DNS, network, timeout, 5xx, 429) | heartbeat `DEGRADED`, not ready, reason "broker outage (network) since ..."; the first failure is logged in full, then a summary every 10 min; `BROKER OUTAGE` alert after 15 min, `BROKER RECOVERED` when it returns | nothing to do for the process: it stays up, retries every 30 s to 5 min and reconciles by itself. Existing positions cannot be managed while the broker is unreachable, so check connectivity if it lasts |
| Credentials refused (HTTP 401/403) | heartbeat `DEGRADED`, category `auth` in the reason, retried with backoff | fix the keys in `.env`, then `docker compose up -d trading_bots`; waiting does not help |
| Market data unreachable, broker up | heartbeat `DEGRADED` ("market_data outage ..."); `MARKET_DATA OUTAGE` alert after 15 min | stops and a confirmed kill switch keep running on broker quotes; no new entries until data returns |
| After any outage | not ready, "broker reconciliation pending (since: ...)" | automatic: entries resume once open orders and positions have been reconciled |
| Risk reading cannot be validated | heartbeat `SUSPECT`, alert after 3 cycles | nothing is liquidated; check the broker connection and `tools.reconcile_position` |
| Internal (programming) fault | heartbeat `FAULT` with the error; liveness is not refreshed, so the container goes unhealthy and the watchdog restarts the process after 30 min | read the traceback in `docker compose logs trading_bots` (printed once per distinct error) |
| Order outcome unknown | `ORDER OUTCOME UNKNOWN` alert after 1 h, then every 6 h; that strategy opens no new entries and the order keeps its budget reservation (never released by age) | check the order in the Alpaca dashboard by client order id, then `python -m tools.reconcile_order` (dry run) and `... release ORDER_ID --broker-filled-qty QTY --note ... --confirm` |
| HTTP 429 (rate limited) | "rate_limited" in the reason; every thread using that key pauses (Retry-After, at most 5 min) | if frequent, set `SINGHQUANT_POLYGON_REQUESTS_PER_MINUTE` / `SINGHQUANT_ALPACA_REQUESTS_PER_MINUTE` to the subscription's real limit |
| Ledger discrepancy | `LEDGER DISCREPANCY` alert | `python -m tools.reconcile_position` |
| Disputed fill (`inconsistent_fill`, policy P-8) | `[execution] ... kept open as inconsistent_fill (fill dispute #N)`; `FILL DISPUTE UNRESOLVED` alert after 1 h, then every 6 h; that strategy opens no new entries; `tools.reconcile_order` shows `FILL DISPUTE #N` | usually nothing: the engine ends the dispute by itself when the broker reports figures that agree with the ledger. If it persists, follow "Resolving a disputed fill" below. A release is always refused |
| Crash loop (3 unclean exits that ended within 6 h) | `CRASH LOOP: SAFE MODE` alert; no new entries | find the cause, then `python -m tools.safe_mode clear --note ... --confirm` |
| Thread died, restart budget spent | `STRATEGY THREAD FAILED - NOT RESTARTING` | that strategy's positions are unmanaged: intervene now |
| Storage/schema error at start | `STARTUP FAILED` alert, exit 2 after 5 min | fix `./database` (see the message), `docker compose up -d` |

### Resolving a disputed fill

A fill is **disputed** when the broker's report contradicts what is booked,
or contradicts itself:
- a filled quantity that cannot be booked: missing, larger than requested, or
  smaller than already booked;
- a status that contradicts the quantity: "filled" with less than the whole
  order, or "rejected" with shares. A 5-share order reported filled with 2
  books nothing;
- a final report that revises the average price of booked shares;
- a quantity increase without a price.

The engine, at submission and at every later check, applies the same
status and quantity rules as the manual resolution below. A small rounding
difference (one part in a million of the order) is accepted. A partial fill
("partially_filled", or "canceled" or "expired" with part filled) is not a
dispute.

The order stays open as `inconsistent_fill` and books nothing that the
report does not prove. The strategy opens no new entries until the dispute
ends (owner policy P-8).

What does not end a dispute:
- a report whose status is not final: a working "partially_filled" snapshot
  or a status the engine does not recognise, even when it repeats the booked
  figures exactly;
- a later "order not found" from the broker;
- a report without a price;
- a failed lookup or an outage;
- a restart;
- `tools.reconcile_order release`, which refuses a disputed order whatever
  quantity is given.

Each of these is added to the dispute's evidence, with the time and the
number of times it was seen.

A genuine new fill reported while the order is still working at the broker
is booked, and is recorded in the evidence. The order stays disputed until a
final report confirms it, so the unfilled balance keeps its reservation and
entries stay blocked.

**Protective exits still run.** A stop or kill-switch sell of the booked
shares is allowed once the broker has reported the disputed buy final, or
has no record of it. Such a buy cannot fill any more. While a disputed buy
may still fill, and for a disputed sell, sells of that symbol stay blocked.

**1. Wait for the automatic path.** The engine checks the order each cycle.
The dispute is closed as `resolved_auto` in two cases:
- the broker reports a **final** status whose quantity and average price
  agree with the ledger;
- the broker reports a final status with a consistent fill that the engine
  can book.

A RECONCILE row with status `dispute_resolved` is written. Do not touch the
database while this can still happen.

**2. Read the dispute.** This is read-only:

```bash
docker compose exec trading_bots python -m tools.reconcile_order                       # open orders, with FILL DISPUTE #N
docker compose exec trading_bots python -m tools.reconcile_order disputes --order ORDER_ID
```

It prints the booked figures and the broker's figures when the dispute
opened (the original evidence), then every later observation.

**3. Establish the true final figures at the broker.** Take them from the
broker's own records, not from the dashboard of this system:
- Alpaca dashboard, Orders: search by the client order id shown in step 2.
  Read the final status.
- Account, Activities, fills: the quantity and price of every fill of that
  order.

Compute the total filled quantity and the quantity-weighted average price.
If the order is still working at the broker, wait or cancel it there first:
only a final status can be resolved.

**4. Stop the writer, then dry-run.** Stop the trading container
(`docker compose stop trading_bots`) so that the figures cannot change while
you check them. The resolution is a compare-and-set: if the engine resolved
the dispute first, it refuses instead of booking twice. Then:

```bash
docker compose run --rm --no-deps trading_bots python -m tools.reconcile_order resolve ORDER_ID \
  --broker-status canceled --broker-filled-qty 2 --broker-avg-price 101 \
  --operator "your name" --note "Alpaca order page and fills activity: 2 @ 101, canceled"
```

The dry run changes nothing and shows exactly what would change. Example
from a test database, where 2 shares were booked at $100 and the broker's
final report says $101:

```
Order #1 stable buy 5 SPY, dispute #1: final report revises the average of the 2.0 booked shares from 100.0 to 101.0
  booked now      2 @ 100
  broker (yours)  canceled 2 @ 101
  last recorded   canceled 2 @ 101 (2026-12-19T17:39:30.728451)
  ledger change   qty +0, cash -2.00, realized P&L +0.00
  position        2 @ 100 -> 2 @ 101
DRY RUN: nothing changed. Check every figure against the broker, then add --confirm.
```

If some of the bought shares have been sold since, the dry run shows how the
correction is split. Same dispute, but one of the two shares was sold at $80
before the resolution:

```
Order #1 stable buy 5 SPY, dispute #1: final report revises the average of the 2.0 booked shares from 100.0 to 101.0
  booked now      2 @ 100
  broker (yours)  canceled 2 @ 101
  last recorded   canceled 2 @ 101 (2026-12-20T01:22:56.677103)
  ledger change   qty +0, cash -2.00, realized P&L -1.00
  position        1 @ 100 -> 1 @ 101
DRY RUN: nothing changed. Check every figure against the broker, then add --confirm.
```

**How a buy's price correction is split.** The tool replays the symbol's
ledger events since the order's first fill, using average-cost accounting.
It replays them twice: once as booked, and once with the order's fills at
the broker's price.
- The replay as booked must reproduce every recorded quantity, every
  recorded average and the current position. Otherwise the tool refuses.
- The difference between the two replays gives the split:
  - the part carried by shares sold since goes to realized P&L;
  - the rest goes to the cost of the shares still held.
- Cash moves by the whole difference.

It never estimates the split from the current quantity alone.

A sell's proceeds correction is realized in full, because the cost of the
shares sold does not change.

**5. Confirm.** Repeat the same command with `--confirm`. In one
transaction it:
- recomputes the plan, and refuses if it differs from what the dry run
  printed (for example because a sale was booked in between). Nothing
  changes; run the dry run again and re-check it;
- updates the order to the broker's final figures;
- books any unbooked shares;
- corrects the cost (buy, split as above) or proceeds (sell) of booked
  shares;
- moves cash by the exact dollar difference;
- writes a `DISPUTE_RESOLUTION` ledger event and the RECONCILE journal row
  (`dispute_resolved_manual`). Either both are written or neither is.

The dispute is closed as `resolved_manual` with your name, the note, the
time and the adjustments. Its original evidence is kept unchanged.
`disputes --all` shows the whole history. Then start the container again
(`docker compose start trading_bots`).

**What it refuses, changing nothing:**
- an order that is not disputed, or a dispute already resolved, including one
  the engine resolved first;
- a status that is not final;
- more shares than requested;
- "filled" with less than the full quantity;
- "rejected" with shares;
- shares without a price;
- **fewer shares than are booked.** It never un-books. A real shortfall is a
  position discrepancy for `tools.reconcile_position`;
- a sell of more shares than the ledger holds;
- a buy correction larger than the cost of the shares still held;
- **a buy correction the ledger history cannot allocate reliably.** The
  message names the cause and ends "The correction cannot be allocated
  reliably, so nothing was changed and the dispute stays open: resolve it
  with the owner". The causes are:
  - the order has no broker order id;
  - its fill events do not match what is booked;
  - an event's quantity or average does not follow from the events before
    it;
  - the history does not end at the current position;
  - an event other than a fill or an adoption of shares changed the symbol
    after the order's fill, for example a write-off or an earlier dispute
    resolution;
- unbooked shares filled at a time the ledger does not record:
  - for a buy, when a sale, or a quantity change other than a fill or an
    adoption (a write-off, for example), was booked after the order was
    submitted;
  - for a sell, when a purchase or adoption, or such a quantity change, was
    booked after the order was submitted;
- figures that differ from the broker's last recorded report. If the broker
  has corrected its fills since, add `--evidence-differs` and say so in
  `--note`. The resolution records that it overrode the evidence.

Nothing is ever written off: the ledger ends equal to the broker's figures. If
the procedure refuses and you believe the broker is right, stop and keep the
strategy blocked until the owner has decided. Never edit the database by hand.

Outage behaviour, the recommended restart policy and the physical outage drill
are explained in `FOURTH_PASS_VALIDATION.md` sections 8 to 12. To rehearse
outages without any network or credential, run
`python -m tools.outage_simulation --list`.
