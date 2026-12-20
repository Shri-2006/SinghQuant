# SinghQuant Engineering Audit

Audit date: 2026-09-14
Audited artifact: `SinghQuant-main.zip` (GitHub download, not a git clone) plus `2026-09-14T16-57_export.csv`, an export of the live `trades` table (6,276 rows, 2026-04-15 to 2026-09-14) that the project owner placed in the folder during the audit.
Auditor: Claude (AI-assisted audit performed with the project owner). This document records what was found, why it happened, how it was fixed, and how each fix was validated. Nothing in it is a performance claim, and every historical number below comes from the export or from arithmetic on the configuration.

---

## 0. Executive summary

SinghQuant is a three-strategy paper-trading system (XGBoost "stable", XGBoost "risky1", PPO "risky2") sharing one Alpaca paper account, one SQLite trade log, and one Polygon daily-bar feed. The anomalies the owner remembered are explained by a small number of structural defects rather than by market losses:

1. **No strategy owns anything.** All three bots read, size, exit and kill-switch against account-wide Alpaca state. On 2026-06-02 risky1 sold stable's AMZN position (risky1 had never bought AMZN). On 2026-07-07 both bots' kill switches liquidated the whole account within 25 seconds of each other.
2. **The kill switch decided on one formula and logged another.** The decision compared account equity with a strategy's notional starting capital; the logged "-94.95%" was drawdown from an in-memory peak. Forty minutes before the switch fired, stable had sold $204 of AAPL at a profit; the reading that fired was not a market loss.
3. **BUY rows log shares; SELL rows log dollars.** Across 3,020 SELL rows, SELL `quantity` divided by the shares bought equals the logged price within 1% at the median. "0.1446 bought, 51.2 sold" is $50 of TSLA bought and $51 of TSLA sold.
4. **Logged prices are the previous session's close.** In all 408 (strategy, asset, day) groups there is exactly one distinct price.
5. **Risky1 oscillated because its momentum exit and its ML entry are independent predicates on the same static bar.** 248 of its 250 SELL rows are momentum exits; the median gap between consecutive trades is 2.36 minutes, one loop cycle. None of those 248 exits recorded a PnL, so the equity-curve throttle never saw them.
6. **Orders were logged before the broker confirmed them.** MSFT shows 13 BUY rows worth $584 in a period where only $191 was ever sold; SAP shows the same stop-loss "close" logged four times in 16 minutes.
7. **ATR scaling used dollars where a fraction of price was expected**, so every kill and warning threshold was silently 1.5x wider than configured.
8. **Risky2 (PPO) observed the oldest bar of its 200-day window, sampled actions randomly, had no risk controls, and was configured for the live Alpaca endpoint.**
9. **Scheduled retraining never ran** (job added paused), and running bots never reloaded models anyway.

The deployed instance was still running the old code during the audit: the export's last rows are a risky1 TSLA BUY at 16:47:34 UTC and SELL at 16:49:55 UTC on the audit day.

All of the above is fixed in this working copy, covered by 151 collected tests (68 original, 41 first-pass, 15 second-pass and 27 third-pass regression cases against a fake broker; 150 run in CI, one network-dependent test deselected), and documented below. A second, adversarial pass over the first-pass fixes found nine further defects in the new code (section 11), and a third pass driven by independent reviewers confirmed seven of eight further concerns, including a write-off that booked itself as a broker sale and a position lookup that read transient broker failures as "no position" (section 12); all fixed and tested. What could not be fixed from a ZIP (training models, the missing live database, the Alpaca-side cause of the July 7 reading) is stated in sections 9 and 11.5. **The system is not declared deployment-ready**: nothing has been exercised against the real broker.

---

## 1. Phase 0: Repository health and restoration audit

### 1.1 Inventory

| Area | Files | Notes |
|---|---|---|
| Entry point | `run.py` | Starts APScheduler retrain job, then one daemon thread per strategy |
| Strategies | `strategies/stable.py`, `strategies/risky1.py`, `strategies/risky2.py` | stable and risky1 were near-identical copies (about 230 lines each); risky2 a separate design |
| Core | `core/config.py`, `core/features.py`, `core/logger.py` | Config, indicator features, SQLite logging |
| Data | `data/polygon_fetcher.py`, `data/sentiment_fetcher.py`, `data/macro_fetcher.py`, `data/discord_notifier.py` | Polygon OHLCV, RSS+TextBlob sentiment, SearXNG/SAP/Gemini macro, Discord webhooks |
| Models | `models/train.py`, `models/retrain.py`, `models/rl_environment.py`, `models/rl_train.py`, `models/regime_detector.py` | XGBoost, retrain scheduler, Gym env, PPO, ADX/VIX regime |
| Risk | `metrics/risk_manager.py`, `metrics/equity_curve_filter.py`, `metrics/risk.py` | Kill-switch thresholds, FULL/THROTTLE/HALT, Sharpe/Sortino/MDD |
| Broker | `paper_trading/alpaca_paper.py` | Thin wrapper around `alpaca-trade-api` |
| Backtest | `backtesting/engine.py`, `backtesting/run_backtest.py` | vectorbt |
| Dashboard | `dashboard/streamlit_app.py`, `dashboard/streamlit_app_v2.py`, `dashboard/compare.py` | Two Streamlit apps; compose ran v1 |
| Tests | `tests/` (6 files, 68 tests) | Features, metrics, risk manager, regime, RL env, backtest engine |
| Ops | `Dockerfile`, `docker-compose.yml`, `setup.sh`, `.github/workflows/test.yml` | Python 3.11 |
| Docs | `README.md`, `DECISION_LOG.md`, `RESULTS.md`, `OPTIMIZATION_RECOMMENDATIONS.md`, `ORACLE_SETUP.md`, `WEEK*.md` | The decision log was used as evidence |

**Missing from the ZIP (gitignored):** `.env`, `trades.db`, `models/*.pkl`, `models/risky2_*.zip`, `backtesting/results/`, `*.log`. The trade-log export supplied by the owner substitutes for `trades.db` as evidence but is not a database the system can run on.

### 1.2 How the project is meant to run

1. `bash setup.sh` (installs `requirements.txt`, then reinstalls `alpaca-trade-api` and `websockets` to work around a conflict).
2. `.env` with Alpaca and Polygon keys (optional Discord, SAP AI Core, Gemini).
3. Train models (`models/train.py` had its `__main__` guard commented out, so the README's instruction did nothing; RL via `train_all_tickers()`).
4. `python run.py`; `streamlit run dashboard/streamlit_app.py`.

### 1.3 Environment findings on the audit machine

| Item | Finding |
|---|---|
| Python | 3.14.7 only (project targets 3.11; README said 3.10+) |
| git | Not installed; folder is not a repository. A pristine copy of the original tree was snapshotted before any change so every modification could be diffed (section 8.4) |
| Pinned requirements on 3.14 | `numpy==2.2.6` has no 3.14 wheel and fails to build without a C compiler, so the pinned set cannot install here |
| Unpinned install | pandas 3.0.5, numpy 2.5.3, xgboost 3.4.1, scikit-learn 1.9.1, gymnasium 1.3.0, APScheduler 3.11.3, stable-baselines3 2.9.0, torch 2.14 CPU, polygon-api-client 1.16.3, alpaca-trade-api 3.0.0 (`--no-deps`) all import and the original 56 collectable tests pass on them |
| vectorbt | 1.1.0 installs but fails to import with plotly 7 (removed `scattermapbox`); works with `plotly<7` |

### 1.4 Dependency and API-drift findings

- `alpaca-trade-api==3.0.0` is the deprecated Alpaca SDK. It pins `websockets<11`, `aiohttp==3.8.2`, `urllib3<2`, `msgpack==1.0.3`; `aiohttp 3.8.2` does not build on Python 3.12+. CI already installed it with `--no-deps`; `setup.sh` used a different, non-equivalent workaround.
- `polygon-api-client` needs `websockets>=10` (the conflict above).
- `XGBClassifier(use_label_encoder=False)`: parameter removed in XGBoost 2.x (warning only).
- `datetime.utcnow()` deprecated since 3.12 (logger, Discord notifier).
- `feeds.reuters.com` RSS is offline; `feedparser` returns an empty feed, silently.
- `SEARXNG_URL` hardcoded to `localhost:8080`; the macro breaker returns CLEAR anywhere without SearXNG.
- `get_risk_free_rate` calls Polygon `get_last_trade("I:TNX")`; indices have no trades, so it always fell back to 4% after a network call on every metric computation.
- `polygon_fetcher.get_latest_price` returned `.iloc[0]`, the oldest bar in the window (dead code, but wrong).

---

## 2. Phase 1: Architecture as actually implemented (before the fix)

### 2.1 Runtime topology

```
run.py (main thread: sleeps forever)
 |- APScheduler BackgroundScheduler  -> retrain_all()   [job added PAUSED: never fires; issue M-01]
 |- Thread "stable"  -> strategies.stable.run()
 |- Thread "risky1"  -> strategies.risky1.run()
 |- Thread "risky2"  -> strategies.risky2.run()   [only if FEATURE_FLAGS.risky2_enabled]
                              |
        all three use  get_api(strategy)  -> ONE Alpaca account (same key pair)
        all three write to   trades.db    -> ONE `trades` table, ONE `heartbeat` table
```

There was no execution, portfolio or order layer. Each strategy module contained its own copy of the kill switch, position lookup, sizing, order submission and logging.

### 2.2 The per-ticker lifecycle (stable and risky1, original code)

```
Alpaca account.portfolio_value  (account-wide, shared by all bots)
        |
Polygon get_latest_bar(ticker)  -> 200 DAILY bars (last bar = previous session close on free tier)
        |
build_features() + add_sentiment_to_df()  (one constant sentiment per ticker per day)
        |
current_price = last daily close        current_atr = last ATR in DOLLARS
        |
get_position_size(strategy, ACCOUNT equity, MAX_POSITION_SIZE * throttle, atr$)
        |     drawdown vs CAPITAL[strategy]; atr$ / ATR_BASELINE(fraction) -> always clamped 1.5x
        |
current_pos = Alpaca get_position(ticker).market_value   (ACCOUNT-wide, DOLLARS)
        |
[risky1] momentum_5 < 0 and current_pos > 0 -> close_position(ticker) (ACCOUNT-wide); log SELL qty=$
        |
stop loss: Alpaca avg_entry_price (account-wide) vs stale daily close
        |
regime gate (ADX / ATR / VIX / macro)  -> XGBoost predict on the last feature row
        |
BUY : qty = (max_pos$ - current_pos$) / stale_close; market order; log BUY qty=shares
SELL: close_position(ticker) (ACCOUNT-wide); log SELL qty=market_value$
        |
trades.db  (no order id, no fill price, no fill qty, no status)
```

Order status, fills, rejections and pending orders were never read back.

### 2.3 Risk layers (original)

| Layer | Where | Baseline | Scope | Effect |
|---|---|---|---|---|
| Kill switch | `check_kill_switch` in each strategy | `get_portfolio_risk_level` used `CAPITAL[strategy]` | Account equity | `api.close_all_positions()` (account-wide), then the thread exits |
| Warning | same | same | Account equity | halves `max_pos` for new buys only |
| Per-trade stop | `should_close_position` | Alpaca `avg_entry_price` vs stale close | Account position | `close_position(ticker)` |
| Equity-curve filter | `get_trading_state` | SQLite `pnl IS NOT NULL` rows | Per strategy by log rows | HALT skipped the whole cycle, including stop-loss checks |
| VIX / macro | `get_regime_for_strategy` | FRED VIX, SearXNG score | Global | Blocks new risky entries only |
| Risky2 | none of the above | | | No kill switch, no stop, no gate, no throttle |

### 2.4 Position ownership model (original)

Broker positions are account-wide; there was no local ledger; `CAPITAL` and `MAX_POSITION_SIZE` were notional and never enforced against the account; the symbol lists did not overlap at the time of the ZIP but had overlapped earlier (AMZN, see 4.3) and nothing prevented overlap.

### 2.5 Dead, duplicated and unfinished components

- Duplicated: `stable.py` and `risky1.py` shared about 200 identical lines.
- Dead: `get_latest_price` (wrong and unused), `is_crypto`, an unused `is_market_open` import, commented-out legacy blocks in `logger.py` and `regime_detector.py`, the live-URL path, dashboard v1 versus v2.
- Unfinished: dynamic screeners (WEEK9), confidence system (Week11), financial-health analyzer; `risky1` model trained on `["SPY"]` only ("temporary placeholder").
- Inconsistent: DECISION_LOG (2026-04-11) records "peak equity" as the drawdown baseline; the code used starting capital for the decision and peak only for the message.

---

## 3. Historical evidence and how it was analysed

Source: `2026-09-14T16-57_export.csv`, columns `timestamp, strategy, asset, action, price, quantity, pnl, reason` (the original 9-column `trades` table). Analysed with pandas; the scripts are reproduced in appendix A so the numbers can be regenerated.

### 3.1 Shape of the data

| strategy | BUY | SELL | KILL_SWITCH | SELL reasons |
|---|---|---|---|---|
| stable | 239 | 72 | 1 | 59 "ML signals SELL", 13 "Stop loss or portfolio risk triggered" |
| risky1 | 260 | 250 | 1 | 248 "Momentum turned negative", 2 "ML signals SELL" |
| risky2 | 2,753 | 2,700 | 0 | 2,700 "PPO agent chose SELL" |

Time span 2026-04-15 13:30 UTC to 2026-09-14 16:49 UTC. Realized PnL is present on 52 stable SELLs (sum +$78.56), 2 risky1 SELLs (+$2.53) and 0 risky2 SELLs.

### 3.2 Findings that are directly measurable in the export

| Finding | Measurement |
|---|---|
| SELL `quantity` is dollars | For every SELL, `quantity / (shares bought since the previous SELL) / logged price`: median 0.99 (risky1, n=249), 1.00 (risky2, n=2,700), 1.00 (stable, n=71) |
| Logged price is one value per day | Distinct prices per (strategy, asset, day): exactly 1 in all 408 groups |
| Risky1 trades once per loop cycle | Median gap between consecutive risky1 trades on the same symbol: 2.36 min; 10th to 75th percentile 2.355 to 2.53 min. Loop = 4 x 20 s + 60 s = 140 s |
| Momentum exits carry no PnL | 248 of 248 "Momentum turned negative" rows have `pnl` NULL; 5 of 13 stop-loss rows and 15 of 61 ML-SELL rows also NULL |
| Busiest days | risky1 AMD 2026-06-10: 103 trades; risky1 TSLA 2026-07-28: 90; risky2 436 to 463 trades per day 2026-06-19 to 06-25, up to 68 per coin per day |
| Risky2 hold time | Median 33.27 min (30-minute hold + one cycle); 111 of 2,700 sells inside 30 min (restarts lose the in-memory open time) |
| Dust top-ups | 143 of 239 stable BUY rows are under $5 (median stable BUY $1.86) |
| Phantom BUY rows | MSFT 2026-04-27 to 06-10: 13 BUY rows totalling 1.4477 sh (about $584) against a $200 per-symbol cap, then one SELL of $191.61; similar for IWM (9 buys, $628 vs $208 sold), SAP (14 buys, $384 vs $213), AAPL (4 buys, $566 vs $189) |
| Repeated "close" of the same position | SAP 2026-04-24: stop-loss SELL rows at 13:32:23 ($389), 13:39:46 ($213), 13:44:55 ($213), 13:48:17 ($213) |
| Cross-strategy liquidation | 2026-06-02 13:32:14 risky1 AMZN SELL $195.29 "Momentum turned negative"; risky1 has zero AMZN BUY rows in the whole history; stable had bought 0.7634 AMZN on 06-01 and re-bought 0.7655 at 13:32:55 |
| Kill switches | 2026-07-07 14:11:18.514 risky1 pnl=-0.949473; 14:11:43.111 stable pnl=-0.949497. Last trade before: 13:32:45 stable SAP BUY $200; 13:31:23 stable AAPL SELL $204.40 pnl +$12.49 |
| Recovery after the kill | risky2 resumed 07-08 09:17; stable 07-20 13:30; risky1 07-28 13:31 |

---

## 4. Investigations

### 4.1 Investigation 1: July 7 "-94.95%" kill switch on stable and risky1

**Code path.** Both `check_kill_switch` functions did:

```python
equity   = float(account._raw['portfolio_value'])          # ACCOUNT-wide
_peak_equity[strategy] = max(_peak_equity[strategy], equity)  # in memory, starts at CAPITAL
drawdown = (equity - peak) / peak                            # printed and logged
risk     = get_portfolio_risk_level(strategy, equity)        # DECIDES: (equity - CAPITAL) / CAPITAL
```

Two different drawdowns existed:

| Quantity | Formula | Used for |
|---|---|---|
| Logged | (account equity - in-memory peak) / peak | print, `pnl` column, Discord |
| Deciding | (account equity - CAPITAL[strategy]) / CAPITAL[strategy] | safe / warning / critical |

**What the export proves.**
- Both switches fired within 25 seconds on nearly identical values (-0.949473 and -0.949497). Their peaks were initialised differently (1000 and 200) so the values can only coincide if both peaks had been overwritten by the same observed account equity. The equity source was therefore account-wide and shared.
- The deciding condition needs account equity <= $850 for stable (-15% of 1000) and <= $140 for risky1 (-30% of 200). Both fired, so the reading was <= $140. With a logged -94.95%, the in-memory peak was about equity / 0.0505, i.e. at most about $2,770.
- Forty minutes earlier (13:31 to 13:32 UTC) stable sold $204 of AAPL for +$12.49 and bought $200 of SAP, normal activity for an account holding roughly $1,400 to $2,700 of assets. No trades occurred between 13:32:45 and 14:11:18. A real 95% loss in a long-only book of SPY/QQQ/AAPL/MSFT/DIA/IWM/SAP/AMZN plus small AMD/crypto positions cannot occur in 40 minutes.
- The trade record after the event is consistent with the account having been liquidated by `close_all_positions()` (called by both bots): risky2 restarted from empty on 07-08 (every coin BUY-first), stable resumed on 07-20, risky1 on 07-28. The staggered resume dates match the deciding formula: after a restart the peak resets to CAPITAL and the decision compares account equity with 850 (stable) and 140 (risky1), so each bot could only come back once the owner's restarts and the account level allowed it.

**What cannot be proven.** Why Alpaca returned a value <= $140 at 14:11 UTC on 2026-07-07 (a transient bad `portfolio_value`, a paper-account reset, or a mis-marked position) is not visible in the export or the code. The Alpaca account activity history for that day would settle it.

**Root cause (confirmed regardless of the trigger's origin):**
1. The kill switch protected the wrong quantity: account equity against one strategy's notional capital. With three strategies in one account, stable's "15%" switch actually meant "account down to $850" and risky1's "30%" meant "account down to $140". The protection was far weaker than configured on the way down, and when it finally fired it liquidated every strategy's positions, twice.
2. A single unvalidated reading was enough to fire it. There was no comparison with the previous reading, no NaN/zero check, no confirmation cycle.
3. The logged number was not the deciding number, so the audit trail could not explain the decision.
4. The peak lived in process memory, so restarts erased the high-water mark and made "drawdown from peak" meaningless as a historical record.

**Disproven:** genuine portfolio destruction (timeline in the export), position-sizing error as the trigger (no trades between the last normal trade and the switch), incorrect peak tracking as the trigger (the peak only affects the logged number, not the decision).

### 4.2 Investigation 2: TSLA BUY 0.1446 versus SELL about 51.2 (Aug 27)

| Step | Value |
|---|---|
| `MAX_POSITION_SIZE["risky1"]` | 200 x 0.25 = **$50.00** |
| BUY qty = `round((max_pos - current_pos) / current_price, 4)` | round(50 / 345.82, 4) = **0.1446** |
| SELL "quantity" logged = `current_pos` = `get_position(ticker).market_value` | **dollars** |
| Implied live price = 51.225 / 0.1446 | $354.25 (2.4% above the stale 345.82) |

The export shows 22 such round trips on 2026-08-27 alone (13:31 to 18:00 UTC), every BUY exactly 0.1446, every SELL between $50.2 and $51.24, every price 345.82, every SELL reason "Momentum turned negative", every gap 2 min 21 s to 2 min 24 s. Across all 3,020 SELL rows in the history the same dollars-versus-shares relationship holds (section 3.2).

**Conclusion (confirmed):** no 51-share sale happened. The order path was unit-consistent (dollars converted to shares once, on BUY; SELL used `close_position`, which sold the 0.1446 shares the account held). Only the log mixed units. Any analysis reading `quantity` as shares sees a 350x buy/sell ratio that did not exist.

**Disproven:** percentage-as-shares, dollars-as-shares in the order path, target-weight confusion, accidental shorting.

### 4.3 Investigation 3: cross-strategy position ownership

| Question | Answer (original code) |
|---|---|
| How are positions represented? | Only at the broker, account-wide |
| Strategy ownership? | None: no ledger, no tag, no per-strategy account |
| Can two strategies trade the same symbol? | Yes. AMZN was in both lists in early June 2026 |
| Can one strategy liquidate another's inventory? | Yes: `close_position(ticker)` on a shared symbol; `close_all_positions()` from any kill switch; stop-loss and momentum exits on the account's `avg_entry_price` and `market_value` |
| Reconciliation? | None |

**Confirmed incident, 2026-06-02 13:32:14 UTC.** risky1 logged `AMZN SELL 261.26 195.29 "Momentum turned negative"`. risky1 has no AMZN BUY anywhere in the 6,276 rows. Stable had bought 0.7634 AMZN the day before (0.739 + 0.0206 + 0.0038 shares at 270.64). The risky1 momentum exit saw `current_pos = market_value > 0` on the account, called `close_position("AMZN")`, sold stable's shares, and logged $195.29. Stable, seeing no position 41 seconds later, bought 0.7655 AMZN again at 13:32:55. This is exactly the hypothesised failure, executed in production.

**Confirmed incident, 2026-07-07.** Both kill switches called `close_all_positions()`, which includes risky2's crypto (risky2 has no kill switch of its own and restarted from empty the next day).

**Verdict:** the architecture was unsafe for multi-strategy operation in one account. Fixed in C-02.

### 4.4 Investigation 4: rapid BUY/SELL churn

**Timing.** Risky1's loop is `for 4 tickers: trade; sleep 20` then `sleep 60`: 140 s plus latency. The export's median gap between consecutive risky1 trades is 2.36 min. Each cycle produced one trade, alternating BUY and SELL.

**Mechanism (confirmed).** Within a trading day every input is constant: the last daily bar does not change, so `momentum_5`, the features, the regime and the prediction are identical every cycle. Entry and exit were evaluated independently:

```
cycle N   : no position -> momentum exit skipped (needs position) -> regime ok -> predict == 1 -> BUY
cycle N+1 : position    -> momentum_5 < 0 -> SELL "Momentum turned negative"   [ML not consulted]
cycle N+2 : no position -> predict == 1 -> BUY ...
```

When `momentum_5 < 0` and the model predicts 1 on the same bar, the system is a two-state oscillator with a one-cycle period. 248 of risky1's 250 SELLs are momentum exits, so this mechanism accounts for essentially all risky1 selling. No hysteresis, cooldown, minimum hold, pending-order check or last-signal memory existed. Each round trip paid the spread twice.

**Secondary contributors.**
- Momentum-exit SELLs recorded no `pnl` (computed but never passed to `log_trade`), so the equity-curve filter, whose job is to throttle a cold streak, saw none of these 248 exits.
- Stable's "top-up" logic bought the difference between `max_pos` and market value whenever it was at least $1: 143 of 239 stable BUYs are under $5.
- Risky2 sampled its policy (`deterministic=False`), so each cycle's HOLD/BUY/SELL was a random draw; 2,753 buys and 2,700 sells in five months, median hold 33 minutes (the 30-minute guard plus a cycle).

**Disproven:** polling frequency alone (repeating the same decision cannot alternate it), live-price noise (there were no live prices), threshold jitter.

**Root cause:** no state machine. Entry and exit were unrelated predicates on the same data and could both be true at once.

### 4.5 Investigation 5: identical prices

`current_price = float(df['close'].iloc[-1])` from `get_latest_bar(ticker, timespan="day")`. On Polygon's free tier the latest completed daily bar is the previous session's close, so the value is constant all day: exactly one distinct price per (strategy, asset, day) in all 408 groups. It is a signal price, not an order price and not a fill. Market orders filled at live prices (about $354 in the TSLA example) that were never captured. Consequences: the per-trade stop compared a live entry price with a stale close, so intraday moves could not trigger it until the next day; realized PnL was computed from the stale price.

### 4.6 Investigation 6: Risky2 PPO path

| Stage | Finding |
|---|---|
| Action space | `Discrete(3)`: 0 HOLD, 1 BUY, 2 SELL. Not continuous, not a weight, not a delta ("normalized [-1,1]" hypothesis disproven) |
| Observation at inference | `TradingEnvironment(df).reset()` set `current_step = 0`, so the observation was `df.iloc[0]`: the **oldest** of 200 daily bars, with position and unrealized-PnL slots always 0 |
| Sampling | `deterministic=False`: random draws |
| Sizing | `qty = round(max_pos / price, 4)` with `max_pos = $50`: unit-consistent; SELL logged dollars (same log bug) |
| Risk stack | None |
| Endpoint | `PAPER_MODE["risky2"] = False`: live URL |
| Train/inference consistency | Same feature functions; raw price levels (per-ticker models mitigate). The "missed opportunity" reward uses the next bar's price (hindsight shaping in training; not an observation leak) |
| Hold-time state | In-memory; lost on restart (111 of 2,700 sells inside the 30-minute hold) |
| Model path | `MODEL_DIR = "models"` relative to the working directory |

---

## 5. Additional findings from the general audit

Listed here; each is a numbered issue record in section 7.

Risk integrity: ATR unit mismatch (H-01); HALT skipped exits (H-05); starting-capital baseline contradicting the decision log (C-03); no equity validation (C-03); kill switch permanent-by-accident after restart (C-03).
Execution and accounting: BUY logged before fill (H-06); no pending-order tracking (H-06); SELL rows in dollars (H-03); PnL from stale price, momentum exits without PnL (H-03); KILL_SWITCH rows storing a fraction in the dollar `pnl` column (M-04).
ML validity: risky1 trained on SPY only (M-02); cross-ticker leakage in the split and a constant sentiment column (M-03); in-sample backtests in RESULTS.md (M-03); last-row label of 0 (M-03); retraining paused and never reloaded (M-01); import-time model load crashed startup when no model existed (M-01).
State and observability: heartbeat stale threshold (60 s) shorter than the cycle (M-05); metrics computed on dollar rows as returns (M-04); dashboard risk panel reproducing the account-versus-capital error (M-04).
Security and configuration: live endpoint for risky2 (C-01); no credentials in the repository; infrastructure identifiers in docs (L-02).

---

## 6. Severity ranking and remediation plan (as presented at the checkpoint)

| # | Issue | Severity | Status |
|---|---|---|---|
| C-01 | Risky2 configured for the live endpoint; live path unguarded | CRITICAL | Fixed |
| C-02 | Kill switch liquidates the shared account; no strategy ownership | CRITICAL | Fixed |
| C-03 | Kill switch decides on account equity vs strategy CAPITAL; logged number differs; no validation; in-memory peak | CRITICAL | Fixed |
| H-01 | ATR in dollars divided by a fractional baseline | HIGH | Fixed |
| H-02 | Entry/exit oscillation and dust top-ups | HIGH | Fixed |
| H-03 | SELL logs dollars; no fill/order data; missing PnL | HIGH | Fixed |
| H-04 | Risky2 observes the oldest bar, samples actions, has no risk stack | HIGH | Fixed |
| H-05 | HALT blocks stop-loss evaluation | HIGH | Fixed |
| H-06 | Phantom BUYs on rejected orders; no pending-order guard; repeated closes | HIGH | Fixed |
| M-01 | Retrain job paused; models never reloaded; import-time load crash | MEDIUM | Fixed |
| M-02 | Risky1 model trained on SPY only | MEDIUM | Fixed (code); models must be retrained |
| M-03 | Train/test leakage; constant sentiment; in-sample backtests; last-row label | MEDIUM | Fixed (code); documented in RESULTS.md |
| M-04 | Metrics on dollar rows; KILL_SWITCH fraction in `pnl`; dashboard risk panel | MEDIUM | Fixed |
| M-05 | Heartbeat stale threshold | MEDIUM | Fixed |
| M-06 | Dependency conflicts on modern Python | MEDIUM | Fixed |
| L-01 | Duplicated loops, dead code, docs drift | LOW | Fixed |
| L-02 | Infrastructure identifiers in docs | LOW | README cleaned; ORACLE_SETUP.md left for the owner |

Decisions that change trading behaviour were made explicitly with alternatives recorded: C-02 (ledger versus separate accounts), C-03 (two-reading confirmation), H-02 (which anti-churn mechanism), M-03 (training changes).

---

## 7. Issue records

Each record follows: Problem, Severity, Evidence, Root cause, Impact, Investigation, Fix, Why this fix, Validation, Remaining risk, Interview takeaway.

### C-01 Live endpoint reachable without opt-in

**Problem.** `core/config.py` had `PAPER_MODE["risky2"] = False`, and `get_api` mapped `False` straight to `https://api.alpaca.markets`. Nothing else guarded the live path.
**Severity.** CRITICAL (real-money path in a paper-only system).
**Evidence.** Source inspection of `core/config.py` and `paper_trading/alpaca_paper.py`. The export shows risky2 trading on the paper account through 2026-09, so the flag was flipped after risky2 was last enabled, or paper keys were rejected by the live endpoint; either way the configuration in the ZIP would route risky2 live if live keys were ever placed in `.env`.
**Root cause.** A per-bot boolean with an inverted, easily-misread comment ("flip to false to make risky2 live") and no second factor.
**Impact.** Real orders from an untested RL bot.
**Investigation.** Read the config, traced `get_api`, checked the dashboard and `run.py` for any endpoint reporting (none).
**Fix.** All strategies `PAPER_MODE = True`. `resolve_base_url` raises `LiveTradingBlocked` unless `SINGHQUANT_ALLOW_LIVE_TRADING=I_UNDERSTAND_REAL_MONEY` is set in the environment. `run.py` prints each strategy's endpoint in a preflight and refuses to start if misconfigured. Optional per-strategy paper keys (`ALPACA_API_KEY_<STRATEGY>`).
**Why this fix.** Two independent, explicit conditions are required for live money; the safe state is the default and is visible at startup.
**Validation.** `tests/test_engine.py::test_live_endpoint_is_blocked_without_opt_in`; `run.py` booted with dummy keys shows all three strategies on the paper URL (section 8.3).
**Remaining risk.** Someone editing the env var deliberately.
**Interview takeaway.** Safety switches need a default-safe state and an explicit, hard-to-misread opt-in, not a boolean with a comment.

### C-02 No strategy ownership of positions

**Problem.** All strategies read, sized, exited and kill-switched against account-wide broker state.
**Severity.** CRITICAL.
**Evidence.** 2026-06-02 risky1 AMZN SELL of $195.29 with zero risky1 AMZN buys ever; 2026-07-07 two `close_all_positions()` calls 25 seconds apart; source inspection of every `api.get_position` / `close_position` / `close_all_positions` call.
**Root cause.** Alpaca positions carry no owner. The design assumed one bot per symbol list and never persisted what each bot had bought; `CAPITAL` per strategy was a label, not an enforced budget.
**Impact.** One strategy can liquidate another's inventory; strategy P&L and drawdown are unmeasurable; a kill switch in one strategy destroys the others.
**Investigation.** Traced `get_current_position` and both SELL branches in stable/risky1/risky2; searched the export for symbols traded by more than one strategy (AMZN) and for SELLs without prior BUYs by the same strategy.
**Fix.** `core/portfolio.py`: per-strategy `positions` (qty, average entry, opened_at), `strategy_state` (cash budget, peak equity, kill-switch state, critical streak), `signal_state`, `orders` and `equity_snapshots` tables in the same SQLite file, added by an additive migration. `core/execution.py` sells only the ledger quantity, never calls `close_position`/`close_all_positions`, and reconciles drift when the broker holds less than the ledger (write-off with a `RECONCILE` row). `close_all_strategy_positions` replaces the account-wide emergency close. Startup reports unowned broker positions and adopts them only with `SINGHQUANT_ADOPT_BROKER_POSITIONS=1`.
**Why this fix.** It gives every quantity an owner without requiring new broker accounts, works with the existing database, and makes the invariant "sell only what you bought" enforceable in one place. Alternative considered: three Alpaca paper accounts (strongest isolation; supported via optional per-strategy keys but requires the owner to create accounts). Alternative rejected: tagging orders with `client_order_id` only (fills and manual trades would still be unattributed).
**Validation.** `test_execution.py`: `test_one_strategy_cannot_liquidate_anothers_position` (the June 2 scenario), `test_close_all_only_touches_own_positions`, `test_strategy_cannot_sell_more_than_it_owns`, `test_ledger_drift_written_off_when_broker_has_nothing`, `test_strategy_equity_is_independent_of_account_equity`; `test_engine.py::test_kill_switch_needs_two_confirmations_then_closes_only_own_positions`; `test_migration_and_startup.py::test_existing_broker_positions_are_reported_not_adopted_by_default`.
**Remaining risk.** Manual trades in the Alpaca UI are invisible until the next reconcile; the ledger trusts fills reported by the broker.
**Interview takeaway.** When a shared resource has no ownership concept, the application must keep its own ledger; "who owns this" cannot be derived after the fact.

### C-03 Kill switch on the wrong quantity, wrong baseline, unvalidated reading

**Problem.** Decision drawdown used `CAPITAL[strategy]` as the baseline against account equity; the logged drawdown used an in-memory peak; no validation of the reading; the thread exited on fire, and restarts re-fired.
**Severity.** CRITICAL.
**Evidence.** July 7 rows (section 4.1); DECISION_LOG 2026-04-11 stating peak equity was chosen; `get_portfolio_risk_level` using `start = CAPITAL[strategy]`.
**Root cause.** Two implementations of "drawdown" grew side by side: the peak version was added for the message, the capital version was left in the deciding function. Equity was the account's because there was no strategy equity to use (C-02).
**Impact.** Weak protection on the way down, account-wide liquidation when it fired, a log that could not explain the decision, no recovery path.
**Investigation.** Compared the printed formula with the deciding function; computed which account level each strategy's threshold implied ($850 and $140); checked the export for what preceded the switch (a normal $204 sale 40 minutes earlier) and how the bots came back (staggered, matching the capital baseline).
**Fix.** `strategies/common.py::evaluate_risk`: equity = strategy cash budget + own positions at the cycle's mark prices; missing marks value the position at entry (never zero); `validate_equity` rejects NaN/inf/non-positive readings and moves larger than 50% in one cycle as "suspect" (no entries, no kill) unless the next reading agrees; peak persisted in `strategy_state`; a single `risk_level_from_drawdown` decides and the same drawdown is written to `equity_snapshots`; the kill switch needs `KILL_SWITCH_CONFIRMATIONS = 2` consecutive critical readings; it closes only the strategy's positions and sets a persisted `halted` flag that survives restarts until `tools/reset_kill_switch.py` is run.
**Why this fix.** The deciding and logged numbers are now the same value from the same function; the baseline is the intended peak; bad data cannot fire the switch on its own; the switch is scoped to the strategy that tripped it. Alternative considered: keep single-reading firing (faster reaction) - rejected because the one documented firing was almost certainly a bad reading, and a two-to-four-minute delay is acceptable for a daily-bar paper system.
**Validation.** `test_engine.py`: `test_kill_switch_ignores_account_equity`, `test_kill_switch_needs_two_confirmations_then_closes_only_own_positions`, `test_logged_drawdown_equals_deciding_drawdown`, `test_implausible_equity_jump_is_suspect_and_does_not_kill`, `test_nan_or_inf_equity_is_rejected`, `test_missing_marks_do_not_create_drawdown`; `test_atr.py`/`test_risk.py` still pass on the backward-compatible `get_portfolio_risk_level`.
**Remaining risk.** The Alpaca-side cause of the July 7 reading is unknown; the confirmation delay is one cycle.
**Interview takeaway.** A safety control must log the exact value it decided on, and must never act on a single unvalidated input.

### H-01 ATR units

**Problem.** `get_atr_adjusted_thresholds` divided ATR in price units by `ATR_BASELINE` in fraction-of-price units.
**Severity.** HIGH (risk integrity).
**Evidence.** `build_features` on synthetic SPY/TSLA/BTC-like series gives ATR of $14.9 / $10.3 / $2,124, i.e. scale factors 995 / 685 / 141,569 before clamping; the existing tests passed fractional values (0.030) and therefore never exercised the real magnitudes.
**Root cause.** The config comment documented fractions; the caller passed the raw feature. The unit was implicit.
**Impact.** Every warning and kill threshold was 1.5x wider than configured (stable kill at -22.5%, risky1 at -45%), for every asset, always.
**Fix.** `atr_as_fraction(atr, price)` in `metrics/risk_manager.py`; the engine converts before any threshold or sizing call; config comment states the unit.
**Why this fix.** Normalising at the boundary between the feature layer and the risk layer is the only place both units are known.
**Validation.** `test_engine.py::test_atr_dollars_are_converted_to_fraction_before_scaling` (asserts the old input yields -0.225 and the converted input yields the intended tighter/wider values); original `test_atr.py` unchanged and passing.
**Remaining risk.** None known.
**Interview takeaway.** Unit mismatches between modules are invisible to tests that only exercise one module with hand-picked inputs.

### H-02 Oscillation and dust top-ups

**Problem.** Independent entry and exit predicates; no per-bar state; sub-$5 top-ups every cycle.
**Severity.** HIGH.
**Evidence.** Section 4.4; 143 of 239 stable BUYs under $5.
**Root cause.** No state machine; the exit rule was added "before the ML check" (DECISION_LOG 2026-04-03) without checking the entry rule against it.
**Impact.** Two market orders per cycle paying the spread; equity-curve filter blind because the exits logged no PnL.
**Fix.** In `strategies/common.py`: `can_enter` refuses a BUY while the strategy's own exit condition is already true on this bar and refuses re-entry on the bar just exited (`ONE_ACTION_PER_BAR`); `can_discretionary_exit` enforces `MIN_HOLD_SECONDS` (persisted `opened_at`) and no discretionary exit on the entry bar; emergency exits bypass both; top-ups only when the position is below 90% of target (`MIN_TOPUP_FRACTION`).
**Why this fix.** It removes the contradiction at its source (buying into a bar that would immediately sell) instead of adding a timer that would delay but not remove the oscillation. Alternatives considered: momentum hysteresis (changes the strategy's signal; category B), a fixed 15-minute cooldown (would still trade every 15 minutes on the same bar). Both are recorded as options, not implemented.
**Validation.** `test_engine.py`: `test_no_entry_when_momentum_exit_condition_already_true` (4 cycles, 0 orders), `test_oscillation_sequence_collapses_to_one_round_trip` (BUY, deferred, SELL on the new bar, no re-entry: exactly one round trip), `test_repeated_identical_buy_signals_do_not_multiply_exposure`, `test_no_dust_top_ups_when_price_drifts`, `test_stop_loss_bypasses_min_hold_but_discretionary_sell_waits`.
**Remaining risk.** Fewer momentum exits means positions are held through a negative-momentum bar they entered on; this is intended.
**Interview takeaway.** Trading logic needs an explicit state machine; two independent rules that can both be true produce oscillation, and no threshold tuning fixes that.

### H-03 Log units and missing execution data

**Problem.** SELL rows logged dollars in `quantity`; no order id, status, fill quantity or fill price; momentum exits logged no PnL; PnL computed from the stale price.
**Severity.** HIGH (data integrity).
**Evidence.** Section 3.2 ratio table; 248 momentum exits with NULL PnL.
**Root cause.** `current_pos` (market value) was reused as the "quantity" argument; `realized_pnl` was computed but omitted from one of the three `log_trade` calls.
**Fix.** `core/logger.py` adds nullable columns (`signal_price, order_id, status, filled_qty, filled_avg_price, strategy_position_before, account_position_before, risk_state, model_output`) by additive migration; `core/execution.py` writes exactly one row per order with the broker's fill data; `quantity` is always shares; realized PnL comes from the ledger's average entry and the fill price.
**Why this fix.** Only the execution layer knows the fill; logging there removes the three divergent call sites.
**Validation.** `test_execution.py::test_buy_fill_updates_ledger_and_logs_shares`, `test_sell_logs_shares_not_dollars`, `test_rejected_order_creates_no_position`; `test_migration_and_startup.py::test_legacy_database_is_migrated_in_place_and_history_preserved` (legacy rows preserved and recognisable by `status IS NULL`).
**Remaining risk.** Historical SELL rows remain in dollars; documented in README.
**Interview takeaway.** Log the outcome, not the intention; and never reuse a variable across units.

### H-04 Risky2 inference and risk

**Problem.** Observation from row 0; stochastic sampling; no risk controls; volatile hold-time state; CWD-relative model path.
**Severity.** HIGH.
**Evidence.** `env.reset()` sets `current_step = 0`; `_get_observation` reads `self.df.iloc[self.current_step]`; `deterministic=False`; risky2's 2,753/2,700 trade count and 111 sub-30-minute holds.
**Root cause.** The training environment was reused for inference without a "latest row" entry point.
**Fix.** `models/rl_environment.py::build_live_observation` (latest row, real position value and entry price, same layout as training via the shared `build_observation`); `strategies/risky2.py` uses it with `deterministic=True`; risky2 now runs in the shared engine and therefore has the stop loss (12%), strategy-level kill switch, throttle and a persisted 30-minute hold; `PAPER_MODE` true; `MODEL_DIR` absolute.
**Why this fix.** The agent finally sees the state it was trained to see (current features and its own position) and the strategy is subject to the same controls as the others.
**Validation.** `test_engine.py::test_ppo_live_observation_uses_latest_bar_and_real_position` (asserts the last row's feature value and the position slots; the env still starts at row 0 for training), `test_stop_loss_bypasses_min_hold_but_discretionary_sell_waits`, `test_equity_strategies_pause_when_market_closed_but_crypto_trades`; `test_r1.py` unchanged and passing.
**Remaining risk.** No PPO checkpoints exist in the ZIP, so a real model was not loaded; the reward design and raw-price features remain as they were (category C).
**Interview takeaway.** Reusing a simulator object for live inference is a classic train/serve skew; the observation builder must be shared and the inference path must inject live state.

### H-05 HALT blocked exits

**Problem.** `if state == "HALT": continue` skipped the ticker loop entirely, including stop-loss and momentum exits.
**Severity.** HIGH.
**Evidence.** Source inspection of both run loops.
**Root cause.** HALT was implemented as "skip the cycle" rather than "no new risk".
**Fix.** The engine always evaluates exits; HALT (and critical/suspect risk levels) only set `allow_entries = False`.
**Validation.** `test_engine.py::test_halt_blocks_entries_but_still_runs_exits` (HALT created from real closed-trade rows; BUY ignored, stop loss still fires).
**Interview takeaway.** "Stop trading" must be split into "stop adding risk" and "keep reducing risk".

### H-06 Phantom BUYs, repeated closes, no pending-order guard

**Problem.** `log_trade("BUY")` ran right after `submit_order` regardless of outcome; `close_position` was logged every cycle until the position disappeared; nothing tracked open orders.
**Severity.** HIGH.
**Evidence.** MSFT 13 BUY rows ($584) vs one $191 SELL; SAP stop-loss "close" logged four times in 16 minutes on 2026-04-24; risky2 on 2026-06-03 logging four to five $50 BUYs per coin but selling $47 to $50.
**Root cause.** Fire-and-forget order submission with no read-back.
**Fix.** `core/execution.py::submit_and_track`: records the order, submits, polls `get_order` until terminal or timeout, applies only the filled quantity to the ledger, writes the status; `has_open_order` (backed by `reconcile_open_orders`, which also applies fills that completed while the process was down) refuses a new order for a symbol with an open one; `MIN_ORDER_NOTIONAL` and finite-quantity checks.
**Why this fix.** Reconciling against the broker's own order record is the only source of truth for what happened.
**Validation.** `test_execution.py::test_partial_fill_applies_only_filled_quantity_then_reconciles`, `test_pending_order_blocks_duplicate_submission`, `test_restart_does_not_duplicate_and_late_fill_is_applied_once`, `test_rejected_order_creates_no_position`, `test_invalid_quantities_are_refused`; `test_engine.py::test_partial_fill_is_topped_up_not_duplicated`.
**Remaining risk.** Order status polling uses the deprecated SDK; a broker outage leaves orders "open" locally until reconciled.
**Interview takeaway.** Any side effect against an external system needs a read-back and an idempotency key.

### M-01 Retraining never ran; models never reloaded; import crashed without models

**Evidence.** `add_job(..., next_run_time=None)`: verified with APScheduler 3.11 that the job's `next_run_time` is `None` (paused). `model = load_model(...)` at module import raised `FileNotFoundError` when no `.pkl` existed, which prevented `run.py` from starting at all.
**Fix.** `first_run_time()` schedules the first run one interval after boot; `ModelHandle` loads lazily and reloads when the file's mtime changes; strategies skip entries (and still manage exits) when no model exists.
**Validation.** `test_engine.py::test_retrain_job_is_actually_scheduled`, `test_missing_model_skips_entries_without_crashing`; `run.py` boot test in 8.3.

### M-02 Risky1 model trained on SPY only

**Fix.** `train_and_save("risky1")` uses `RISKY1_ASSETS`. Engineering fix (the code called it a placeholder), not tuning. Models must be retrained by the owner.

### M-03 Training validity

**Evidence.** `train_test_split(shuffle=False)` over rows stacked ticker-by-ticker made the test set "the last ticker(s)", whose dates overlap the training tickers' dates; `add_sentiment_to_df` stamped today's score on two years of rows; `create_labels` kept a last row labelled 0; RESULTS.md backtests ran over the training window.
**Fix.** Per-ticker chronological split before stacking; sentiment 0.0 during training (feature layout unchanged so live inference still matches); last row dropped; explicit `FEATURE_COLUMNS` with `features_for_model` validating names, finiteness and model width; `run_backtest.py` evaluates the hold-out tail by default (`--full` for the old in-sample numbers); RESULTS.md annotated.
**Why this fix.** These are correctness fixes to the evaluation, not performance tuning; no parameters were changed against historical results.
**Validation.** `test_migration_and_startup.py::test_create_labels_and_time_split`, `test_engine.py::test_model_feature_width_mismatch_is_detected`, `test_nan_feature_row_never_reaches_the_broker`.
**Remaining risk.** Raw price-level features remain (category C: replacing them with returns needs a proper backtest).

### M-04 Metrics and dashboard accounting

**Fix.** `dashboard/compare.py` and the v2 leaderboard compute per-trade returns as `pnl / CAPITAL`; equity-curve filter ignores KILL_SWITCH rows; KILL_SWITCH rows no longer store a fraction in `pnl`; the v2 risk panel shows each strategy's ledger equity and drawdown from its persisted peak plus a "who owns what" table; docker-compose runs v2.
**Validation.** `test_engine.py::test_equity_curve_filter_ignores_kill_switch_fraction_rows`; dashboards byte-compile; not exercised in a browser (no credentials).

### M-05 Heartbeat threshold

**Fix.** `HEARTBEAT_STALE_SECONDS = 600`; heartbeat written after every ticker.

### M-06 Dependencies

**Fix.** `requirements.txt` with compatible ranges verified on 3.14; `requirements-py311-pinned.txt` with the original pins for Docker/3.11; `setup.sh` and CI use one recipe (alpaca `--no-deps` plus loose transitive deps); `plotly<7` for vectorbt; CI matrix 3.11 (pinned) and 3.12 (ranges); lazy Polygon clients so importing modules needs no key.

### L-01 Structure and dead code

**Fix.** One engine (`strategies/common.py`); strategy modules are declarative contexts; dead `get_latest_price` corrected; `utcnow` replaced; `tools/reset_kill_switch.py`; README rewritten with historical context preserved; DECISION_LOG entry added.

### L-02 Identifiers in documentation

**Finding.** No API keys, tokens or `.env` in the repository. `ORACLE_SETUP.md` contains a personal email, a Tailscale IP, OCI tenancy/subnet/image OCIDs and an SSH username; the README contained two public VM IPs (removed). OCIDs alone cannot authenticate, but they narrow an attacker's search. **Recommendation:** move `ORACLE_SETUP.md` out of the public repository or redact the identifiers; rotate the Alpaca and Polygon keys as a precaution given the age of the deployment (no evidence of exposure was found).

---

## 8. Validation summary

### 8.1 Test suite

```
python -m pytest tests/ -q --deselect tests/test_regime.py::TestVIXSignal::test_get_vix_returns_float_or_none
108 passed, 1 deselected
```
Environment: Python 3.14.7, pandas 3.0.5, numpy 2.5.3, xgboost 3.4.1, scikit-learn 1.9.1, gymnasium 1.3.0, stable-baselines3 2.9.0, torch 2.14 CPU, vectorbt 1.1.0, plotly 6.9.0, APScheduler 3.11.3, alpaca-trade-api 3.0.0, polygon-api-client 1.16.3. The deselected test fetches VIX from FRED over the network and is excluded from CI for determinism.

Original tests: 68 (all pass unchanged). New tests: 41 in `tests/test_execution.py` (13), `tests/test_engine.py` (23) and `tests/test_migration_and_startup.py` (5), driven by `tests/fakes.py::FakeAlpaca` (account-wide positions, configurable fill/partial/reject/pending behaviour, market clock).

Mapping to the required regression invariants:

| # | Invariant | Test |
|---|---|---|
| 1 | Cannot sell more than owned | `test_strategy_cannot_sell_more_than_it_owns` |
| 2 | One strategy cannot liquidate another's position | `test_one_strategy_cannot_liquidate_anothers_position`, `test_close_all_only_touches_own_positions`, `test_kill_switch_needs_two_confirmations_then_closes_only_own_positions` |
| 3 | Sizing units consistent | `test_buy_fill_updates_ledger_and_logs_shares`, `test_sell_logs_shares_not_dollars`, `test_oscillation_sequence_collapses_to_one_round_trip` (0.1446 reproduced) |
| 4 | Repeated identical signals no duplicate exposure | `test_repeated_identical_buy_signals_do_not_multiply_exposure`, `test_no_dust_top_ups_when_price_drifts` |
| 5 | Pending orders prevent duplicates | `test_pending_order_blocks_duplicate_submission`, `test_partial_fill_is_topped_up_not_duplicated` |
| 6 | Emergency exits bypass cooldowns | `test_stop_loss_bypasses_min_hold_but_discretionary_sell_waits`, `test_halt_blocks_entries_but_still_runs_exits` |
| 7 | Drawdown uses valid portfolio equity | `test_kill_switch_ignores_account_equity`, `test_logged_drawdown_equals_deciding_drawdown` |
| 8 | Missing/stale data cannot fake a drawdown | `test_missing_marks_do_not_create_drawdown`, `test_implausible_equity_jump_is_suspect_and_does_not_kill`, `test_nan_or_inf_equity_is_rejected` |
| 9 | Strategy vs account accounting not substituted | `test_strategy_equity_is_independent_of_account_equity` |
| 10 | Restart does not duplicate orders | `test_restart_does_not_duplicate_and_late_fill_is_applied_once` |
| 11 | Partial fills reconcile | `test_partial_fill_applies_only_filled_quantity_then_reconciles` |
| 12 | Rejected orders create no position | `test_rejected_order_creates_no_position` |
| 13 | ML inference receives expected features | `test_model_feature_width_mismatch_is_detected` |
| 14 | Crypto/equity timing separate | `test_equity_strategies_pause_when_market_closed_but_crypto_trades` |
| 15 | NaN/inf fail safely | `test_nan_feature_row_never_reaches_the_broker`, `test_invalid_quantities_are_refused`, `test_nan_or_inf_equity_is_rejected` |

### 8.2 Static checks

All 40 Python files byte-compile (`py_compile`). Every module imports with dummy credentials and no model files.

### 8.3 Boot test

`python run.py` with dummy keys, no models and a temporary database: preflight prints all three strategies on the paper URL, the scheduler starts, both threads start, Alpaca returns 401 for the dummy keys, each thread logs the error and retries in 60 s. The process no longer crashes at import when models are absent.

### 8.4 Not validated (stated plainly)

- No order was sent to Alpaca (no credentials); execution is validated against `FakeAlpaca`, whose surface mirrors the parts of `alpaca_trade_api.REST` the code uses.
- No XGBoost or PPO model was trained or loaded (no data key, no checkpoints); model paths are exercised with stubs.
- The Streamlit dashboards were not opened in a browser.
- The Docker image was not built (no Docker on the audit machine).
- The Alpaca-side cause of the July 7 reading remains unknown.

### 8.5 Files changed

Added: `core/execution.py`, `core/portfolio.py`, `strategies/common.py`, `tools/reset_kill_switch.py`, `tests/conftest.py`, `tests/fakes.py`, `tests/test_execution.py`, `tests/test_engine.py`, `tests/test_migration_and_startup.py`, `requirements-py311-pinned.txt`, `ENGINEERING_AUDIT.md`.
Modified: `core/config.py`, `core/logger.py`, `strategies/stable.py`, `strategies/risky1.py`, `strategies/risky2.py`, `run.py`, `paper_trading/alpaca_paper.py`, `metrics/risk_manager.py`, `metrics/equity_curve_filter.py`, `metrics/risk.py`, `models/train.py`, `models/retrain.py`, `models/rl_environment.py`, `models/rl_train.py`, `data/polygon_fetcher.py`, `data/sentiment_fetcher.py`, `data/discord_notifier.py`, `backtesting/engine.py`, `backtesting/run_backtest.py`, `dashboard/compare.py`, `dashboard/streamlit_app_v2.py`, `docker-compose.yml`, `Dockerfile`, `setup.sh`, `requirements.txt`, `.github/workflows/test.yml`, `.gitignore`, `README.md`, `RESULTS.md`, `DECISION_LOG.md`.
Unchanged: `core/features.py`, `models/regime_detector.py`, `data/macro_fetcher.py`, `dashboard/streamlit_app.py`, all six original test files, the WEEK/planning documents, `ORACLE_SETUP.md`.

---

## 9. Remaining risks, limitations and recommendations

**Unverified**
- Cause of the July 7 equity reading (needs Alpaca account history).
- Behaviour of `alpaca-trade-api 3.0.0` order polling against the current Alpaca API (the SDK is deprecated; `alpaca-py` is the supported successor and a migration is recommended).
- Live database migration on the Oracle host: the migration is additive and tested on a synthetic legacy schema, but the real file should be backed up first.

**Known limitations kept on purpose**
- Daily-bar signal price on Polygon's free tier: intraday stops still wait for the next bar. A quote endpoint would fix this and is a small, separate change.
- Raw price-level features and the risky2 reward design are unchanged (category C: require backtesting before changing).
- Momentum hysteresis was not added (category B: changes the strategy's signal).

**Recommended next steps for the owner**
1. Stop the deployed old code (it was churning TSLA during the audit), back up `trades.db`, deploy this version, start once with `SINGHQUANT_ADOPT_BROKER_POSITIONS=1` if the broker still holds positions.
2. Retrain models with the corrected pipeline; run `backtesting/run_backtest.py` (hold-out) and compare with the in-sample numbers in RESULTS.md to see the honest gap.
3. Rotate Alpaca/Polygon keys; redact `ORACLE_SETUP.md`.
4. Consider one paper account per strategy (`ALPACA_API_KEY_<STRATEGY>`), which makes broker-level statements per strategy possible.
5. Migrate to `alpaca-py`.
6. Add a live quote for stops and consider returns-based features (with a backtest).

---

## 10. Interview preparation

Five real engineering stories from this audit. The investigation was AI-assisted; the owner built the original system, wrote the decision log that made the reconstruction possible, and supplied the trade export that turned hypotheses into confirmed findings. The detail below is enough to explain and defend each story without overstating anyone's role.

### Story 1: The -94.95% that was not a loss

**Situation.** A paper-trading system with three bots sharing one Alpaca account. On July 7 both bots' kill switches fired at "-94.95%" and liquidated everything.
**Problem.** Was 95% of the money really lost?
**Evidence.** The trade log showed a normal, profitable $204 sale 40 minutes before the switch and no trades in between; both bots logged the same number within 25 seconds.
**Investigation.** Traced the kill-switch code and found two drawdown formulas: the deciding one compared account equity with each strategy's starting capital ($1,000 and $200), the logged one used an in-memory peak. Computing what the deciding formula needed showed the account had to read <= $140 for both to fire, from a book worth roughly $1,400 to $2,700 forty minutes earlier.
**Root cause.** The switch acted on a single, unvalidated, account-wide reading that was compared with the wrong baseline; the logged number was a different formula, so the audit trail could not explain the decision.
**Fix.** Strategy-level equity from a ledger, one drawdown function that both decides and logs, rejection of implausible readings, two-reading confirmation, strategy-scoped liquidation, persisted halt state with a manual reset tool.
**Why that fix.** Every element addresses one link in the failure chain; none of them weakens the control.
**Validation.** Six unit tests including "account reads 95% down but strategy is safe" and "one glitch reading is suspect, a persistent one is accepted".
**Result.** The switch now measures what it claims to measure and cannot be tripped by one bad number. The Alpaca-side origin of the reading is still unknown, and I say so.
**Concepts.** Debugging from logs, risk management, defensive programming, observability, state management.
**30-second version.** "Both bots reported a 95% drawdown and liquidated the account. The log showed a normal profitable trade 40 minutes earlier and nothing in between, so I traced the kill switch: it compared account-wide equity with each bot's notional starting capital and logged a different, peak-based number. One bad broker reading tripped both. I replaced it with per-strategy equity from a ledger, a single drawdown function that decides and logs the same value, plausibility checks, and a two-reading confirmation, all under tests."
**90-second STAR version.** Situation: a three-strategy paper-trading system I had built shared one broker account; in July both equity bots halted with a logged 94.95% drawdown. Task: determine whether the loss was real and make the control trustworthy. Action: I reconstructed the timeline from the trade export, which showed a routine profitable sale 40 minutes before and no trades until the switch. Reading the code, I found the decision used (account equity - strategy capital) / capital while the message used (equity - in-memory peak) / peak; both bots fired within 25 seconds on the same number, which is only possible if they were reading the same account-wide value. For both thresholds to trip, the account had to read at or below $140, which no long-only book of index ETFs does in 40 minutes with no trades. So the reading, not the market, was the trigger. I introduced a per-strategy ledger so each bot has its own cash budget and positions, computed drawdown from a persisted peak in one function that also writes the snapshot, rejected NaN/zero/implausible jumps as suspect, required two consecutive critical readings, and scoped the liquidation to the strategy that tripped. Result: 108 tests pass, including scenarios where the account reads 95% down while the strategy is unaffected, and where a glitch reading is ignored but a persistent one is honoured. I could not prove why Alpaca returned that value, and the document says so.

### Story 2: The 51-share sale that was $51

**Situation.** A prior analysis flagged TSLA buys of 0.1446 shares followed minutes later by sells of about 51 shares.
**Problem.** Was the system selling 350 times what it bought?
**Evidence.** The BUY quantity reproduces exactly from configuration: $50 cap / 345.82 = 0.1446. The SELL "quantity" divided by shares bought equals the live price within 1% across all 3,020 SELL rows.
**Root cause.** Three SELL branches passed the position's dollar market value as the `quantity` argument of the logger; the order path itself was unit-consistent.
**Fix.** A single execution layer that logs shares, the signal price, the fill price and quantity, the broker order id and the status; additive schema migration that preserves history and marks legacy rows.
**Validation.** Tests assert the BUY and SELL rows carry the same share quantity and distinct signal/fill prices; a migration test loads a synthetic old-schema database with the Aug-27 rows.
**Concepts.** Data integrity, unit discipline, reading evidence before believing a hypothesis.
**30-second version.** "The suspicious 51-share sale was $51 of market value logged in the quantity column: BUY rows logged shares, SELL rows logged dollars. I proved it arithmetically from the config, then across every sell in the history, and fixed the logging at the one place that knows the fill."

### Story 3: One bot sold another bot's stock

**Situation.** Suspected cross-strategy interference in a shared account.
**Evidence.** June 2: risky1 logged a $195 AMZN sale; risky1 never bought AMZN; stable had bought it the day before and re-bought it 41 seconds later.
**Root cause.** Positions had no owner; every exit used the account's position for the symbol; the kill switch called the account-wide `close_all_positions`.
**Fix.** Strategy-level ledger in SQLite, sells limited to owned quantity, strategy-scoped emergency close, drift reconciliation, opt-in adoption of pre-existing positions.
**Validation.** A test reproduces the June 2 scenario with a fake account holding 50.1446 TSLA (50 stable, 0.1446 risky1): risky1's sell removes 0.1446 and leaves stable's 50.
**Concepts.** System design, ownership and invariants, API integration limits.
**30-second version.** "Alpaca positions are account-wide, and the bots trusted them as their own. The log proved one bot sold another's shares. I added a per-strategy ledger and made the execution layer sell only what the ledger owns, with tests for the exact scenario."

### Story 4: The oscillator

**Situation.** Risky1 bought and sold TSLA every 2 minutes 21 seconds; 22 round trips in one afternoon.
**Investigation.** The gap equals one loop cycle; all inputs are a static daily bar; the momentum exit and the ML entry are evaluated independently, so with momentum negative and the model predicting 1 the system alternates deterministically. 248 of 250 risky1 sells were momentum exits and none logged a PnL, so the throttle meant to catch cold streaks was blind.
**Fix.** A state machine: no entry while the strategy's own exit condition is true on the bar, no re-entry on the bar just exited, minimum hold for discretionary exits, emergency exits exempt, no dust top-ups.
**Why not a cooldown.** A cooldown would still trade every N minutes on the same bar; hysteresis would change the strategy signal. The contradiction had to be removed where it was created.
**Validation.** Four-cycle regression test: the historical BUY-SELL-BUY-SELL sequence now yields one BUY and one SELL.
**Concepts.** State machines, root cause versus symptom, transaction-cost awareness.

### Story 5: Restoring a dormant ML system

**Situation.** A ZIP of an idle repository, no models, no database, Python 3.14 on the machine, pinned dependencies that no longer install.
**Actions.** Snapshotted the tree, probed the pins (numpy wheel missing, aiohttp pin unbuildable, vectorbt versus plotly 7), separated compatible ranges from the historical pins, made imports lazy so the system boots without models or keys, fixed the paused retrain job and the never-reloaded model, replaced the CWD-relative model path, found the PPO inference reading the oldest bar, added a fake broker and 40 regression tests, and wrote the audit as I went.
**Result.** The project starts, all 108 tests pass on the modern stack, CI covers 3.11 (pinned) and 3.12 (ranges), and every historical claim is either reproduced from data or marked unverified.
**Concepts.** Reproducibility, dependency management, test doubles, documentation as an engineering artifact.

---

## 11. Second-pass adversarial review of the first-pass fixes

Performed after the first pass, on the assumption that the first pass contained mistakes. Method: re-read every new or rewritten module (`core/portfolio.py`, `core/execution.py`, `strategies/common.py`, `core/logger.py`, `tests/fakes.py`) looking for crash windows, ordering hazards, unit and state mistakes, and behaviour the fake broker could not have exercised; then write a failing test for each suspicion before fixing it.

### 11.1 Classification

| Id | Defect | Introduced by | Severity | Status |
|---|---|---|---|---|
| S-01 | Order accepted by the broker but never recorded locally (crash or network timeout between `submit_order` and writing the broker id); `"submitting"` was not an "open" status so restart reconciliation ignored it | **First-pass fix** (new execution layer) | HIGH | Fixed + tested |
| S-02 | All frames fetched back to back; the original 20 s spacing that kept Polygon's free tier under its rate limit was removed | **First-pass fix** (regression) | HIGH (operational) | Fixed + tested |
| S-03 | Drift check compared only this strategy's ledger with the account; when the account held less than the sum of all ledgers a strategy could still sell another strategy's shares | **First-pass fix** (incomplete ownership guard) | HIGH | Fixed + tested |
| S-04 | `reconcile_open_orders` raised on an oversized sell fill and ran outside the cycle's exception handling, so one bad order would fail every cycle forever; an order the broker no longer knew (404 after a paper reset) blocked its symbol forever; a broker outage blocked forever | **First-pass fix** | MEDIUM | Fixed + tested |
| S-05 | Ledger fill and order-row update were two transactions (crash between them double-books on restart); a fill reported without an average price was recorded as applied without being applied | **First-pass fix** | MEDIUM | Fixed + tested; the fix itself had a bug caught by its test (see 11.3) |
| S-06 | Dust remainders below the broker's $1 minimum were resubmitted and rejected every cycle | **First-pass fix** (new sell-own-quantity path) | LOW | Fixed + tested |
| S-07 | A rejected BUY was retried every cycle on the same bar (correctly labelled now, but the same broker hammering as the original phantom-BUY pattern) | **First-pass fix** | LOW | Fixed + tested |
| S-08 | Positions in symbols removed from the configured asset list were never marked, stopped out or exited (original code had the same gap; the ledger made it visible) | Original design, surfaced by the ledger | MEDIUM | Fixed + tested |
| S-09 | After a kill switch whose sells were rejected or pending, the halted strategy never retried flattening; open risk with no management | **First-pass fix** (halt semantics) | MEDIUM | Fixed + tested |
| S-10 | Concurrency of three strategy threads on one SQLite file was asserted, not tested | Gap in first-pass validation | LOW | Tested (no code change needed) |

None of these existed as such in the original code, because the original had no ledger, no reconciliation and no order tracking at all; they are the failure modes of the new machinery. The original's equivalents were worse (no recovery at all), but that does not excuse them.

### 11.2 Fixes

- **S-01.** Every order gets a `client_order_id` written to the `orders` row before the order is sent (new nullable column, added by the additive migration). `"submitting"` and `"unresolved"`/`"awaiting_fill_price"` are open statuses. Reconciliation looks up an order by broker id and falls back to `get_order_by_client_order_id`. If `submit_order` raises, the code checks by client id before declaring the order rejected; if the broker has it, execution continues with it.
- **S-02.** The per-ticker sleep moved into the frame-fetch loop (no sleep after the last fetch). Marks remain consistent because the daily close does not change within a cycle.
- **S-03.** Before a sell, `available = account_qty - sum(other strategies' ledgers)`; this strategy may sell at most `available`, writes off the rest as `RECONCILE`, and refuses to submit when nothing is available. Every strategy applies the same rule, so the total sold can never exceed the account.
- **S-04.** Reconciliation never raises: a fill that cannot be booked is logged as `reconcile_error` and the order closed; a 404 closes the order as `unknown_at_broker`; a non-404 error keeps the order blocking (conservative) until it is older than 48 hours, when it is marked `unresolved_stale` with a log row telling the operator to check the broker. The reconcile call in `run_cycle` is also wrapped.
- **S-05.** `apply_fill(order_update=...)` writes the ledger, the cash budget and the order row in one SQLite transaction. A fill without a price leaves `filled_qty` unchanged and parks the order in `awaiting_fill_price` (open) so it is retried.
- **S-06.** A sell whose notional is below $1 is written off with a `RECONCILE` row instead of being submitted.
- **S-07.** A rejected entry sets signal state `BUY_REJECTED` for the bar; `can_enter` refuses until a new bar.
- **S-08.** `run_cycle` manages the union of configured assets and ledger symbols; entries are allowed only for configured assets.
- **S-09.** A halted strategy calls `close_all_strategy_positions` each cycle until its ledger is empty.
- **S-10.** Three threads performing 40 fills each on separate strategies in one database; totals exact, no errors.

### 11.3 Bugs in the second-pass fixes themselves

The first version of the S-05 fix wrote the broker's status (`filled`) onto an order whose fill could not be booked, which made the order terminal and lost the fill; `test_s05_fill_without_price_is_not_marked_applied` failed and the status was changed to a local open state. Two other initial test failures were test-construction mistakes (asserting on a state that the fix had already advanced past; buying at the wrong fake price), not product defects.

### 11.4 Validation

```
python -m pytest tests/ -q --deselect tests/test_regime.py::TestVIXSignal::test_get_vix_returns_float_or_none
123 passed, 1 deselected   (124 collected: 68 original, 41 first-pass, 15 second-pass)
```

### 11.5 What the second pass did not resolve

- **Deployment readiness: not established.** The evidence supports "the failure modes found so far are closed under a fake broker". It does not support "ready to deploy": no order has been sent to Alpaca's paper API with this code, the deprecated SDK's real behaviour for `get_order_by_client_order_id`, crypto symbol formats in `list_positions`, and post-close queued orders has not been observed, no model has been loaded, and the live database has not been migrated. A supervised paper run of at least several market sessions with the dashboard and `equity_snapshots` under review is the minimum before trusting it unattended.
- Realized P&L booked on a `RECONCILE` write-off uses the signal price, which is an estimate.
- The ledger starts every strategy at `CAPITAL` on migration; historical realized P&L stays in the `trades` table and is not carried into the new cash budget. This is a documented accounting reset, not a loss of data.
- Orders queued while the market is closed (DAY market orders submitted after 16:00 ET) are handled as pending and reconciled, but this path is untested against the real broker.

## 12. Third-pass review (independent reviewer concerns, traced before acting)

Scope: eight concerns raised by a second independent reviewer (two of them also raised by a first reviewer), each traced against the actual code, callers, persistence and tests before any change. Suggested fixes were not adopted as given; the design chosen for each is recorded with its reason.

### 12.1 Findings

| Id | Concern | Verdict | Severity | Root cause (when confirmed) |
|---|---|---|---|---|
| T-01 | `_write_off` books internal reconciliation as a broker sale | **CONFIRMED** | HIGH | `_write_off` called `portfolio.apply_fill(..., "sell", price)`, which credits virtual cash at the signal price and books realized P&L exactly like a fill; for dust the shares were not even sold (they stayed at the broker while the ledger was credited) |
| T-02 | ATR-adjusted kill thresholds are dead code in the live path | **CONFIRMED** | HIGH | `evaluate_risk` called `risk_level_from_drawdown(..., None)`; only per-ticker sizing used ATR. The original code had the same gap (its kill switch passed no ATR either) while the decision log, config comments, WEEK7 plan and README all describe an ATR-adjusted kill switch |
| T-03 | Position lookup treats any exception as zero shares | **CONFIRMED** | HIGH | `_account_position_qty` returned 0.0 on every exception; in the sell path that made `available = 0` and wrote off the entire position on a timeout, 5xx or 429 |
| T-04 | Zero/missing/NaN ATR baseline misbehaves | **CONFIRMED** | MEDIUM | Division by a zero baseline raised; `min(1.5, nan)` returns 1.5 in Python, so a NaN input silently widened thresholds to the maximum |
| T-05 | Reconciliation mutations lack durable provenance | **CONFIRMED (design gap)** | MEDIUM | Only a `trades` row with action `RECONCILE` existed; no record of the observed broker quantity, other strategies' claims, cost basis or valuation basis, and fills/adoptions left no journal at all |
| T-06 | Two repeated abnormal readings "confirm" a bad value | **CONFIRMED** | HIGH | The second-pass rule accepted a suspect equity when the next reading agreed within 5%; with static daily bars a corrupt bar is identical every cycle, so it confirmed itself on cycle two and could kill on cycle three. Input validation and state confirmation were conflated |
| T-07 | Engine trusts strategies for the anti-churn invariant | **DESIGN RISK, one demonstrated case** | MEDIUM | `exit_condition_active` is computed by the engine (not reported by strategies), so the momentum path is sound. The PPO decider observes its own position and can legitimately answer BUY when flat and SELL when long on the same static bar; with `ONE_ACTION_PER_BAR["risky2"] = False` this was a 30-minute-period oscillator (2,700 round trips in the export) |
| T-08 | Dependencies cannot be installed on a CPU-only node | **CONFIRMED (operational)** | MEDIUM | `torch==2.11.0`/`torch>=2.2` from PyPI pulls the CUDA build plus nvidia-* packages on Linux; RL, backtest, dashboard and Gemini packages were not separable from the core runtime; `data/macro_fetcher.py` imported `google.genai` at module load |

### 12.2 Fixes

**T-01 / T-05 (accounting and auditability).** `core/portfolio.py` gained a distinct `write_off()` operation and a `ledger_events` journal (new table, additive migration). `apply_fill` is now broker-fills-only and journals `FILL` rows carrying the broker order id; `adopt_position` journals `ADOPT`; `write_off` journals `WRITE_OFF_DRIFT` with no broker order id, the observed broker quantity, other strategies' claims, cost basis and valuation basis. A write-off credits cash at `min(mark, average entry)`, so an internal event can never increase equity or create positive realized P&L: unrealized gains on vanished shares are forfeited, unrealized losses are realized. Dust below the broker's $1 minimum is no longer written off at all: it stays owned, sells return status `dust` with no mutation, and the halted follow-up liquidation tolerates it. The reviewer's suggestion of an `orders` row with `status="written_off"` was rejected: `orders` holds broker semantics only; internal accounting lives in `ledger_events` (the `trades` table keeps a visible `RECONCILE` row for the dashboard, marked `written_off`).

**T-02 (ATR wiring).** Intent was established from four independent documents as "ATR-adjusted". A strategy-level volatility measure was needed because the kill switch is a portfolio decision and ATR is per ticker: `portfolio_atr_fraction` (position-value-weighted mean of held symbols' ATR fractions, `None` when nothing is held or no ATR is usable) now feeds `risk_level_from_drawdown` in `evaluate_risk`. The clamp keeps every threshold inside 0.5x to 1.5x of the configured value (stable kill between -7.5% and -22.5%, risky1 between -15% and -45%), and per-ticker sizing can no longer override a strategy-level warning (`max_pos` is halved whenever the strategy level is warning). Documented consequence: in volatile regimes the kill switch is looser than the static -15% by design, never beyond 1.5x.

**T-03 (fail closed).** `broker_position_qty(api, symbol)` returns `(qty, authoritative)`. Only HTTP 404, Alpaca code 40410000 or the message "position does not exist" count as an authoritative zero; timeouts, 5xx, 429, connection errors, unreadable responses and `APIError` objects without an HTTP response are `(None, False)`. Sells and write-offs are refused for the cycle when the state is unknown; the position keeps being managed and the stop is retried once the broker answers.

**T-04.** `get_atr_adjusted_thresholds` returns the static thresholds for a missing, zero, negative, NaN or infinite baseline or ATR.

**T-06 (validation versus confirmation).** The consecutive-agreement rule is gone. Input validation is now per mark: a mark that moved more than `MARK_MAX_STEP_CHANGE` (50%) from the last accepted mark, or that comes from a bar older than `STALE_BAR_MAX_DAYS` (5), is checked against the broker's own position quote; agreement accepts it, disagreement substitutes the quote, no quote makes the symbol suspect (valued at its last accepted mark; no stop, no signal, no entry on it that cycle). In addition, a critical state is only counted when the broker corroborates every held mark, so a bad print inside the step limit cannot confirm itself; an unavailable quote makes the reading suspect. State confirmation (`KILL_SWITCH_CONFIRMATIONS = 2`) is unchanged, so a genuine corroborated crash still kills on the second cycle. Accepted marks are persisted per position (`positions.last_mark`) and used by the stop loss and the emergency liquidation instead of the raw bar.

**T-07.** `ONE_ACTION_PER_BAR["risky2"] = True`. This is the training semantics of the PPO environment (one step per bar) and closes the demonstrated oscillation; no strategy signal or threshold was changed.

**T-08.** Requirements split into `requirements-core.txt` (paper-trading runtime, CPU only), `requirements-dev.txt`, `requirements-rl.txt` (torch from the CPU wheel index, SB3, gymnasium), `requirements-backtest.txt`, `requirements-dashboard.txt`, `requirements-optional.txt`; `requirements.txt` includes all of them; the pinned file gained the CPU extra index and `setup.sh --pinned --with-rl` installs torch from it first. `setup.sh` takes `--with-rl/--with-backtest/--with-dashboard/--with-optional/--all`. `google.genai` is imported lazily. The core runtime is verified to import and pass `run.preflight()` with torch, Stable-Baselines3, gymnasium, vectorbt, Streamlit, Plotly and google-genai blocked.

### 12.3 Regression tests (tests/test_third_pass.py: 22 test functions, 27 collected cases)

| Id | Tests |
|---|---|
| T-01 | `test_t01_drift_write_off_never_increases_equity_or_books_a_gain`, `test_t01_drift_write_off_at_a_loss_realizes_the_loss_not_a_gain`, `test_t01_dust_is_left_in_place_and_credits_nothing`, `test_t01_apply_fill_is_not_used_for_internal_write_offs` |
| T-02 | `test_t02_live_kill_switch_path_uses_atr_adjusted_thresholds_within_bounds`, `test_t02_missing_or_unheld_atr_falls_back_to_static`, `test_t02_run_cycle_passes_atr_into_the_decision` (end to end through `run_cycle`), `test_t02_strategy_level_warning_halves_size_even_if_ticker_atr_is_wide` |
| T-03 | `test_t03_broker_position_lookup_classification` (6 parametrised cases: genuine missing, timeout, 500, 429, transport, generic), `test_t03_alpaca_style_error_objects_are_classified_correctly` (APIError-shaped objects with `code`/`status_code` properties, including `status_code = None`), `test_t03_successful_lookup_and_transient_failure_do_not_write_off`, `test_t03_engine_keeps_managing_a_position_through_a_broker_outage` |
| T-04 | `test_t04_bad_baseline_or_atr_falls_back_to_static_thresholds` |
| T-05 | `test_t05_every_inventory_change_is_journaled_with_provenance` (cash budget equals CAPITAL plus the sum of journaled cash deltas) |
| T-06 | `test_t06_one_extreme_bad_bar_is_overridden_by_the_broker_quote`, `test_t06_two_identical_bad_bars_do_not_confirm_each_other`, `test_t06_repeated_stale_bar_uses_the_broker_quote`, `test_t06_genuine_rapid_crash_still_kills_quickly`, `test_t06_recovery_after_a_bad_reading`, `test_t06_suspect_symbol_blocks_stop_loss_on_the_bad_price` |
| T-07 | `test_t07_position_dependent_decider_cannot_oscillate_within_a_bar` |
| T-08 | `test_t08_core_runtime_imports_without_optional_packages` (subprocess with the optional modules blocked) |

Tests whose behaviour changed because the semantics changed (updated, not deleted): `test_s06_dust_remainder_is_written_off_not_resubmitted` renamed to `..._is_not_resubmitted_every_cycle` (dust now stays owned); `test_implausible_equity_jump_is_suspect_and_does_not_kill` (a repeated identical bad reading now stays suspect; a corroborated one becomes critical); `test_kill_switch_needs_two_confirmations_then_closes_only_own_positions` and `test_s09_halted_strategy_keeps_trying_to_flatten_leftover_positions` (direct `evaluate_risk` calls now pass a corroborating quote for their 80% move).

Two third-pass tests failed on first run because of their own construction: in both, the 5% stop loss legitimately closed the position on the validated price in cycle one, before the assertion about cycle two. They were rebuilt (a 4% price move on an over-sized adopted position for the threshold test; explicit cycle-one/cycle-two assertions for the stale-bar test). No product change resulted.

### 12.4 Validation

```
python -m pytest tests/ -q --deselect tests/test_regime.py::TestVIXSignal::test_get_vix_returns_float_or_none
150 passed, 1 deselected, 0 failed, 0 skipped, 0 warnings   (151 collected: 68 original, 41 first pass, 15 second pass, 27 third pass including 6 parametrised cases)
pip --dry-run: requirements-core.txt + requirements-dev.txt and requirements-rl.txt both resolve
```

### 12.5 Remaining uncertainty

- Everything above is validated against `FakeAlpaca`. The real `alpaca-trade-api` behaviour for `get_order_by_client_order_id`, the exact exception shape of a missing position, crypto symbol spelling in `list_positions`, and `current_price` freshness on a paper account have not been observed with this code.
- The broker cross-check uses the position record's `current_price`, which exists only for symbols the account holds. A ledger position that the account no longer holds cannot be corroborated; such a symbol is written off on its next exit attempt through the authoritative-404 path, which is the intended outcome.
- A corrupt bar within the 50% step limit that the broker quote also happens to agree with cannot be detected; two independent sources agreeing is the accepted limit of this design.
- The CPU-only Linux install has not been executed on the Acer or HP nodes; only pip resolution and the optional-package-absent import test were run here (Windows, Python 3.14).
- Write-off valuation at `min(mark, cost)` is conservative by construction; the strategy's virtual budget may understate what the shared account actually received for shares sold outside the system. This is documented, journaled, and biased toward halting rather than trading.

**Readiness statement.** The branch is ready for the next stage, controlled Linux integration testing against `FakeAlpaca` and then Alpaca paper, with the specific items above as the checklist for that stage. It is not ready for unattended paper trading and is not evaluated for live trading.

## 13. Phase 1 remediation (branch `claude-remediation`, 2026-10-11)

An independent review of `audit-hardening` (2026-10-11) found that the
branch's own test suite had started failing, plus four defects in the new
code. The owner approved the fixes below, including decisions D1-B
(flag vanished positions, never write them off automatically), D2 (suspect
states alert only, never liquidate) and D4 (strict "absent"
classification, expanded open statuses, CI on every branch). **No risk
threshold, position size or strategy signal was changed.** Everything was
validated against `tests/fakes.FakeAlpaca` and temporary SQLite files only.

| ID | Problem | Fix | Tests |
|---|---|---|---|
| R-1 | Kill switch permanently disabled when a held symbol vanished at the broker during critical drawdown: every reading "suspect", no alert | Broker answers are classified ok/absent/unknown. "Absent" needs Alpaca code 40410000 or "position does not exist"; a bare 404 is unknown. An absent quantity is **flagged** on the position row (ledger, cost, cash and ownership preserved), valued at min(mark, last mark, entry) with a ratchet-down reference, excluded from claims on account shares, and no longer blocks corroboration. Flagged positions stay in the ATR weighting, so thresholds do not move. `suspect_streak` gives alerts after 3 and every 12 suspect cycles plus a recovery alert, and the heartbeat reads `SUSPECT`. The engine never writes off; `tools/reconcile_position.py` does, on `--confirm` only | `test_remediation_killswitch.py` (26) |
| R-2 | Fixture bars hard-coded to 2026-08 aged past `STALE_BAR_MAX_DAYS`, so 16 tests failed from 2026-10-04 | Bars are anchored to today or an injected frozen clock. A guard test rejects literal fixture start dates. CI runs on every branch | `test_remediation_dates.py` (4); suite verified with the clock shifted 0, ±365 and +1825 days |
| R-3 | Sizing ignored the strategy budget (stable could deploy $1,600 of $1,000); risky2's account-cash guard from `main` was dropped | available = cash budget − open buy reservations. The engine sizes inside it, and execution re-checks and reserves in one `BEGIN IMMEDIATE` transaction. risky2's account-cash guard is restored (fails closed). Slippage overdraft blocks buys and alerts once | `test_remediation_budget.py` (12, incl. thread and 4-process races) |
| R-4 | Submit exception plus a failed client-id lookup was recorded as "rejected" although the broker filled it | Only an authoritative 4xx (not 408/409/429) is "rejected"; everything else is "unresolved" (open, reconciled by client id, blocks duplicates, keeps its reservation). Never-acknowledged orders get a 10-minute not-found grace period. Open means "not terminal"; `done_for_day`, `stopped` and `suspended` are now open. A fill without a price stays `awaiting_fill_price` | `test_remediation_orders.py` (31) |

Changed existing tests (policy change, stated explicitly): the tests that
asserted an **automatic** drift write-off (`test_execution.py`,
`test_second_pass.py` S-03, `test_third_pass.py` T-01/T-05) now assert
flag-and-preserve, and check the T-01/T-05 accounting guarantees through the
manual write-off. Three ownership/sizing tests that bought beyond the $1,000
budget now set an explicit budget. `test_s08` seeds the broker position it
adopts.

**Remaining risks after Phase 1**
- A flagged position is valued conservatively but its shares are not at the
  broker. If they were sold outside the system at a gain, the strategy budget
  will not see the proceeds until someone reconciles. Removing an unrealized
  gain from equity can itself move a strategy toward warning/critical.
- A single implausible print (beyond the 50% step) on a flagged symbol is
  ignored because no broker quote exists to check it. Genuine declines are
  followed only in steps under 50% per cycle.
- Crypto fees taken in kind leave a dust shortfall that is now flagged
  instead of written off. Book fees at fill time before enabling risky2.
- An unresolved order whose lookups keep failing blocks its symbol and
  reserves budget for up to 48 h (`UNRESOLVED_ORDER_MAX_AGE_HOURS`). An
  order the broker reports as `done_for_day`/`stopped`/`suspended` forever
  keeps blocking its symbol.
- Budget reservations are atomic per database file. Two processes on
  *different* copies of the database (e.g. the WAL/bind-mount issue H-5)
  are not protected.
- Not addressed in Phase 1 (from the 2026-10-11 review): H-3 kill-switch
  tightness sign-off, H-4 reset tool default, H-5 WAL bind mount, H-6
  models missing from the image, M-1 migration race (the new additive
  columns use the same unlocked migration), M-2 adopt-before-reconcile,
  M-4 kill switch does not cancel open orders, M-5 late-fill P&L missing
  from `trades`, M-7 retrain promotion gate, M-9 ARM64 image build.

---

## 14. Phase 2 infrastructure (branch `claude-infrastructure`, 2026-10-11)

Approved decisions: D1-A (missing models block entries; separate liveness,
readiness and degraded reporting), D2-A (watchdog restart with persistent
crash-loop detection and safe startup reconciliation), D3-A (one-shot migration
service, transactional migrations, read-only dashboard), D4 (the repository is
public, so CI uses native `ubuntu-24.04-arm` runners), D5 (log rotation,
`./database` and `./model_artifacts`, root user kept, `xgboost` unchanged).
**Trading logic, budgets and risk thresholds are unchanged.** Every new gate
blocks only NEW entries. Validation used fake brokers and temporary databases
only; nothing was deployed and no image was built in the sandbox (no Docker
daemon). The image is built and tested by CI on amd64 and arm64.

| ID | Problem | Change | Evidence |
|---|---|---|---|
| I-1 | Single-file DB mount left `-wal`/`-shm` in each container; un-checkpointed commits lost on recreate | `./database` directory volume for every service; `core/storage.py` explicit errors (directory created by Docker, missing or unwritable directory, failed `quick_check`); `tools/db_maintenance.py` (`migrate`, `check`, `checkpoint`, `backup` via the backup API, `cutover-import` from copies); runbook `docs/DEPLOYMENT.md` | `test_infra_storage.py` (12): a writer killed without closing shows the old layout loses commits and `cutover-import` recovers all of them |
| I-2 | Bot and dashboard migrating at once: 34 crashes in 80 starts | One `BEGIN IMMEDIATE` transaction plus a `user_version` stamp; fast path takes no lock; `SchemaTooNew`; WAL switch retried (SQLite fails it without the busy handler); one-shot `migrate` service; dashboard `SINGHQUANT_DB_READONLY=1` | `test_infra_migrations.py` (16); race probe: 40 failures in 80 starts before, 0 in 200 after; the 4-process test fails 9/10 trials without the WAL retry |
| I-3 | Models not persisted; a missing model meant silent no-trading | `SINGHQUANT_MODEL_DIR` volume; `models/artifacts.py` content-addressed atomic publish and `manifest.json` (file, SHA-256, version, metadata, previous entry); hash verified before unpickling; status reported in the heartbeat; alerts every 6 h and on recovery; `tools/model_manifest.py` | `test_infra_models.py` (18): tampered file never unpickled; reader never sees a broken artifact during 15 concurrent publishes |
| I-4 | No SIGTERM handling (SIGKILL after 10 s); heartbeat stale for up to 48 h while paused; no health checks; thread death unnoticed; unlimited restarts | SIGTERM handler plus `init: true`; interruptible, chunked sleeps; `tools/healthcheck.py` (liveness vs readiness vs report); watchdog distinguishes dead or hung (restart) from degraded (keep running); `core/lifecycle.py` crash-loop accounting and persistent SAFE MODE; restart budget; startup reconciliation gate; reconcile before adopt | `test_infra_lifecycle.py` (25), including a real-process SIGTERM test and its control; `test_infra_compose.py` (11) |
| I-5 | ARM64 unverified; post-alpaca packages unpinned | Closure check (all 130 packages available for aarch64 cp311); `requirements-alpaca-runtime.txt` exact pins; `python:3.11-slim-bookworm`; `PIP_NO_CACHE_DIR`; `tools/smoke_imports.py` as a build step; native arm64 CI (tests and image); `docs/ARM64_VALIDATION.md` | resolver dry run, smoke test on 3.11 / 3.13 |

**Remaining risks after Phase 2**
- The image has not been built by the authors. The CPU torch wheel for
  aarch64 (download.pytorch.org was blocked in the sandbox) and the image as
  a whole are validated only by the CI arm64 jobs, and on the host per
  `docs/ARM64_VALIDATION.md`.
- The cutover runbook has not been rehearsed on the real host. Rehearse it
  on a copy (staging directory) first.
- The ledger starts empty: positions held by the old bots are unmanaged
  unless they are closed beforehand or adopted on the first start
  (runbook step 0/7).
- Existing production models have no manifest. Until they are registered
  (runbook step 6) the bots are alive but open no positions, with alerts.
- Plain Docker does not restart an *unhealthy* container. Restarts happen
  only when run.py exits (watchdog / fatal startup). A hung main thread
  would be visible as unhealthy but not restarted automatically.
- A fatal storage or schema error keeps restarting every 5 minutes or so (no
  trading, alerts each time) until fixed. It cannot be counted toward SAFE
  MODE because the database is the thing that is broken.
- Two bot processes on the same database (e.g. a manual `python run.py`
  beside the container) are not prevented. Each counts the other's run as
  unclean, and budgets stay atomic.
- Still open from the Phase 1 review: H-3 kill-switch tightness sign-off,
  H-4 reset-tool default, M-4 kill switch does not cancel open orders, M-5
  late-fill P&L missing from `trades`, M-7 retrain promotion gate (now with
  versioned artifacts and a manifest to build it on).

---

## 15. Fourth-pass reliability audit (branch `claude/cool-curie-rv9ccr`, 2026-12-19)

Scope: the December 18, 2026 paper-trading incident (a household DNS
outage ended in three watchdog exits and a stopped container), outage
recovery, rate limiting, order and fill accounting, optional services and
deployment tooling. Base: `c99c4d0` (`acer-integration-fixes`).

The rules were the same as in earlier passes:
- **No strategy, feature, label, hyperparameter, risk threshold, budget or
  position size was changed.**
- No broker, data provider or real database was contacted.
- Validation used `tests/fakes.FakeAlpaca`, a simulated clock
  (`tests/outage_sim.py`), local 127.0.0.1 HTTP servers and temporary SQLite
  files.

The evidence and procedures are in `FOURTH_PASS_VALIDATION.md`. The
milestone log is `FOURTH_PASS_PROGRESS.md`.

How each finding was discovered is labelled:
- **reproduced**: a test failed on `c99c4d0` before the fix;
- **code**: established by reading the code or the installed SDK source;
- **incident**: follows from the December 18 observations as the owner
  reported them;
- **found by tool**: surfaced while running the new simulation tool.

Statuses:
- **fixed**: corrected and covered by a regression test;
- **mitigated**: risk reduced, with a residual limitation listed;
- **open**: not corrected.

### 15.1 December 18 root cause (summary)

Code-based conclusion, consistent with every reported observation. It is
not confirmed against the raw logs, which stayed on the Acer host.

1. `run_cycle` started with an unguarded `api.get_clock()`.
2. When DNS failed, the exception reached `run_forever`'s generic handler,
   which printed "Unexpected error ... restarting in 60 seconds" and slept
   60 s **without writing a heartbeat**. The loop retried forever, so the
   thread was alive and responsive but silent.
3. After `WATCHDOG_HANG_SECONDS` (1800 s) the supervisor declared it hung and
   exited with code 3.
4. Each restart met the same wall about 30 minutes later:
   - 17:42:36 → 18:12:39 UTC;
   - 18:12:43 → 18:43:03 UTC.
5. The test container's `--restart on-failure:2` was spent after the third
   exit (13:43:04 EST, `Restarts=2`, `ExitCode=3`).
6. When connectivity returned around 16:20 EST, no process was running.
7. SAFE MODE never engaged. It needs 3 unclean exits that **started** within
   3600 s, and exits 30 minutes apart can never be three in such a window
   (`Safe mode: None`).
8. In the simulation of the same timeline, the pre-fix code is declared hung
   at 12:42:04 EST. The first recorded shutdown was at 12:42:32 EST.

### 15.2 Findings

#### F-01 Critical: an external outage became a silent hang and a watchdog exit loop

- **Discovered by:** incident + reproduced.
- **Status:** fixed.
- **Root cause:**
  - `get_clock()` was unguarded.
  - The generic exception handler slept without a heartbeat.
  - No exception classification existed, so a network failure and a
    programming error were handled identically.
- **Consequences:** every outage longer than 30 minutes killed the process.
  With a finite Docker restart policy, trading stopped for good and positions
  were left unmanaged. This is what happened on December 18.
- **Files:** `core/resilience.py` (new), `strategies/common.py`, `core/config.py`.
- **Correction:**
  - `classify_exception` sorts errors into network, timeout, rate-limited,
    server-error, auth or storage-busy. Anything else is an internal fault.
  - A broker outage ends the cycle early with a **DEGRADED** heartbeat
    (alive, not ready, reason given).
  - `run_forever` backs off 30–300 s with equal jitter. Waits are chunked and
    refresh the heartbeat, and each chunk honours SIGTERM.
  - Logging is per-service `ServiceHealth`: the first failure in full, then a
    summary every 10 minutes. An alert is sent once after 15 minutes and again
    on recovery.
  - A market-data outage does **not** end the cycle (see F-08).
- **Tests:** `tests/test_fourth_pass_outage.py` (18), which includes:
  - the December 18 4 h outage run to Monday's open;
  - 24 h;
  - a simulated week with five interruptions;
  - flapping;
  - each service down alone;
  - market close and reopen during an outage;
  - start during an outage;
  - SIGTERM during backoff and during the market-closed wait.

  12 of these 16 outage tests failed on `c99c4d0`.
- **Limitations:**
  - Validated on simulated time and fake services only. The real DNS,
    TLS and proxy behaviour of the Acer host is untested.
  - `get_account` inside the optional Discord heartbeat is skipped when
    Discord is not configured (F-09).

#### F-02 High: an internal fault must still be detected; supervisor messages did not say which failure it was

- **Discovered by:** code.
- **Status:** fixed.
- **Root cause:** once outages are survivable, an always-fresh heartbeat
  would hide a programming error that fails every cycle.
- **Consequences:** a broken strategy could look healthy indefinitely.
- **Files:** `strategies/common.py`, `core/logger.py` (`log_fault_status`),
  `run.py`.
- **Correction:**
  - An unclassified exception is an **INTERNAL FAULT**. It writes status
    `FAULT`, ready 0, with the error, but **does not refresh `last_seen`**.
  - Progress heartbeats are suppressed while faulting, so the watchdog still
    detects it after 1800 s.
  - A traceback is printed once per distinct error, and the fault retries
    with backoff up to 600 s.
  - `Supervisor.describe_failure` reports "thread died", "INTERNAL FAULT ...:
    error" or "hung, no heartbeat for N min; last status".
  - `run.py` turns a startup storage failure into the delayed fatal exit
    instead of a traceback.
- **Tests:**
  - `test_persistent_internal_fault_is_still_detected_by_the_watchdog`;
  - `test_genuinely_hung_thread_is_detected`;
  - `test_dead_strategy_thread_is_still_a_failure`;
  - `test_fault_status_never_refreshes_liveness`;
  - `test_watchdog_message_distinguishes_fault_hang_and_death`;
  - `test_supervisor_startup_storage_failure_is_a_delayed_fatal_exit`.
- **Limitations:** the classification is by exception type and message.
  An unfamiliar network exception from a future SDK would be treated as a
  fault: watchdog-visible, never silently healthy.

#### F-03 High: the crash-loop window could not see 30-minute exit loops

- **Discovered by:** incident + reproduced.
- **Status:** fixed.
- **Root cause:** unclean exits were counted by `started_at` over 3600 s.
  A hang takes 1800 s to detect, so three hang exits never fit.
- **Consequences:** SAFE MODE and the restart budget were unreachable for the
  December 18 failure mode.
- **Files:** `core/lifecycle.py`, `core/config.py`.
- **Correction:** exits are counted by `ended_at` within
  `CRASH_LOOP_WINDOW_SECONDS` = 6 h, which holds `MAX_WATCHDOG_RESTARTS`
  detections. The thresholds themselves (3 exits for SAFE MODE, 5 for the
  restart budget) are unchanged.
- **Tests:**
  - `test_crash_loop_window_can_hold_enough_watchdog_failures`;
  - `test_repeated_thirty_minute_watchdog_exits_reach_safe_mode_and_the_restart_budget`;
  - `test_a_long_run_that_ends_uncleanly_is_counted`.
- **Limitations:** a run that ends uncleanly after a long healthy period is
  counted. This is intended, because it was still a crash.

#### F-04 High: no request timeouts in the Alpaca SDK, the Polygon client or the RSS fetch

- **Discovered by:** code, confirmed against the installed SDK source and a
  local stalled server.
- **Status:** fixed.
- **Root cause:**
  - alpaca-trade-api 3.0.0 passes no `timeout` to requests.
  - polygon-api-client 1.16.3 builds a `urllib3.Timeout` but never passes it
    to its pool.
  - `feedparser.parse(url)` has no timeout.
- **Consequences:** a half-open connection blocks a strategy thread
  indefinitely. That is a genuine hang, ending in a watchdog exit.
- **Files:** `paper_trading/alpaca_paper.py` (`GuardedSession`,
  `harden_client`), `data/polygon_fetcher.py` (`_limited_pool`, `get_client`),
  `data/sentiment_fetcher.py`, `core/config.py`.
- **Correction:**
  - Connect/read timeouts are 10/30 s for the broker and market data, and
    10 s for auxiliary sources.
  - `harden_client` and `get_client` refuse to run if the SDK internals they
    patch have changed. The failure is loud; they never run without timeouts.
- **Tests:**
  - `test_alpaca_sdk_alone_sends_no_timeout` (evidence);
  - `test_alpaca_stalled_read_times_out`;
  - `test_polygon_client_alone_applies_no_timeout` (evidence);
  - `test_polygon_pool_has_real_timeouts`;
  - `test_rss_fetch_has_a_timeout`;
  - `test_harden_client_refuses_unknown_sdk_internals`.
- **Limitations:**
  - Depends on private SDK attributes (`_session`, `_retry`, `_pool`). This is
    guarded and pinned in `requirements-alpaca-runtime.txt`.
  - DNS resolution time is bounded by the OS resolver, not by these timeouts.

#### F-05 High: no shared rate limiting; 429s retried immediately; blocking SDK retries

- **Discovered by:** code + incident: 18 HTTP 429 log matches between 09:35
  and 12:05 EST. **Which provider returned them is not confirmed** (see
  15.4).
- **Status:** fixed.
- **Root cause:**
  - Each thread paced itself alone.
  - Polygon's client retried 429 up to 3 times at a 0.1 s backoff.
  - The Alpaca SDK retried 429/504 with blocking 3 s sleeps, deaf to SIGTERM.
    It would also re-send `POST /orders` on 504.
- **Consequences:** a 429 burst multiplied itself. A retried order submission
  could duplicate an order the broker had already accepted.
- **Files:** `core/ratelimit.py` (new), `paper_trading/alpaca_paper.py`,
  `data/polygon_fetcher.py`, `data/sentiment_fetcher.py`, `metrics/risk.py`,
  `run.py` (process shutdown event), `core/config.py`.
- **Correction:**
  - One sliding-window limiter is shared per provider and key (keyed by a
    hash, never the key itself).
  - A 429 pauses every caller: Retry-After is honoured, capped at 300 s.
    Without it the pause escalates 60/120/240/300 s.
  - Waits end on shutdown, and the request is then not sent.
  - SDK and urllib3 retries are disabled. Retrying belongs to the engine,
    which treats an ambiguous order as unresolved.
  - The rates are configurable:
    - `SINGHQUANT_POLYGON_REQUESTS_PER_MINUTE`, default 5;
    - `SINGHQUANT_ALPACA_REQUESTS_PER_MINUTE`, default 150.
- **Tests:**
  - `tests/test_fourth_pass_ratelimit.py` (28): window, Retry-After, escalation,
    parsing, shutdown, thread safety, and 429 handling for both SDKs against a
    local server;
  - `test_a_429_seen_by_one_strategy_pauses_the_other_strategy_on_the_same_key`.
- **Limitations:**
  - **The 5/min figure is not a verified subscription limit:** confirm it for
    the key in use.
  - The limiter is per process. A second process on the same key (for
    example a manual run) is not paced against it.

#### F-06 High: reconciliation happened once at startup; entries were not gated after an outage

- **Discovered by:** code.
- **Status:** fixed.
- **Root cause:** the startup reconciliation gate was never re-armed.
- **Consequences:** after an outage, new entries could be sized against
  orders or positions that changed while the bot was blind.
- **Files:** `strategies/common.py`, `core/execution.py`.
- **Correction:**
  - Every cycle reconciles open orders and compares held positions with the
    broker.
  - Any outage, unverifiable order or failed position lookup re-arms the gate:
    "broker reconciliation pending (since: ...)".
  - New entries stay blocked until a later cycle establishes both. Exits are
    never gated.
  - While the market is closed, a reachable broker is reconciled so that the
    status does not read "pending" all weekend.
- **Tests:**
  - `test_start_during_an_outage_stays_alive_and_reconciles_when_back`;
  - `test_broker_down_market_data_up`;
  - `test_intermittent_connectivity_flapping`;
  - `test_two_strategies_sharing_one_account_ride_out_an_outage_without_cross_contamination`.
- **Limitations:** policy P-1 applies: one unresolved order blocks **all**
  new entries of that strategy, not just its symbol.

#### F-07 High: unverifiable orders auto-released after 48 h; a bare 404 meant "not found"

- **Discovered by:** code.
- **Status:** fixed.
- **Root cause:**
  - `UNRESOLVED_ORDER_MAX_AGE_HOURS` released any order older than 48 h.
  - `_is_not_found` accepted any 404.
- **Consequences:**
  - A long outage could release an order the broker had filled, freeing its
    budget reservation and allowing a duplicate.
  - A proxy or gateway 404 could close a live order.
- **Files:** `core/execution.py`, `core/portfolio.py`
  (`release_order_manually`), `tools/reconcile_order.py` (new).
- **Correction:**
  - Age never releases an order.
  - Stale unresolved orders are alerted after 1 h, then every 6 h.
  - "Not found" requires Alpaca code 40410000 or "order not found" / "order
    does not exist".
  - A human releases an order with `tools/reconcile_order.py`. It is a dry
    run by default, and it refuses if the broker's filled quantity differs
    from what is booked. Each release is journaled as `released_manual`.
- **Tests:**
  - `test_bare_http_404_does_not_close_an_order`;
  - `test_alpaca_coded_not_found_closes_an_acknowledged_order`;
  - `test_unresolved_order_keeps_its_budget_reservation_through_a_long_outage`;
  - the release-tool tests (3).

  Existing test `test_second_pass.py::test_s04_...` was renamed to
  `..._keeps_blocking_however_old_the_order`. This is a deliberate policy
  reversal.
- **Limitations:** an order the broker truly lost needs an operator.

#### F-08 High: with market data down, held positions had no stop loss

- **Discovered by:** code + reproduced.
- **Status:** fixed.
- **Root cause:** without a bar, `trade_ticker` returned "no-data" before any
  exit check.
- **Consequences:** a Polygon outage disabled stop losses and kill-switch
  exits while the broker still answered.
- **Files:** `strategies/common.py` (`_protective_exit_without_data`).
- **Correction:**
  - A held position with a broker-validated quote (`evaluate_risk` already
    substitutes an independent broker quote for a missing mark) still gets
    its stop loss on our entry price, and the confirmed kill switch.
  - Without a bar nothing else happens: no entry, no model decision, no
    discretionary exit.
- **Tests:**
  - `test_market_data_down_broker_up_keeps_protective_exits`;
  - `test_kill_switch_confirmed_on_broker_quotes_while_market_data_is_down`.
- **Limitations:** valuation uses the broker's last trade price, which is
  not a consolidated quote.

#### F-09 Low/Medium: optional services cost broker requests, flooded logs and leaked the webhook URL

- **Discovered by:** code.
- **Status:** fixed.
- **Root cause:**
  - The Discord heartbeat called `get_account` every cycle even when Discord
    was not configured.
  - It warned on every call, and a failure message could include the webhook
    URL.
  - SearXNG was retried every cycle.
  - A failed sentiment lookup was cached as 0.0 for the whole day.
- **Consequences:**
  - Wasted broker quota and log noise.
  - A secret in the logs.
  - A transient sentiment failure pinned for the day.
- **Files:** `data/discord_notifier.py`, `strategies/{stable,risky1,risky2}.py`
  (`notify_enabled`), `data/macro_fetcher.py`, `data/sentiment_fetcher.py`.
- **Correction:**
  - `notify_enabled` skips the lookup.
  - The "not configured" notice is logged once. Failures are throttled and
    log the exception type only.
  - SearXNG retries after 5 minutes. Sentiment retries after 15 minutes.
- **Tests:** `tests/test_fourth_pass_ops.py` (6 optional-service tests) and
  `test_cycle_with_discord_fred_and_searxng_all_unavailable`.
- **Limitations:** policy P-3 applies: a macro failure still returns CLEAR,
  which is the existing behaviour.

#### F-10 Medium: the kill switch closed positions before persisting the halt

- **Discovered by:** code.
- **Status:** fixed.
- **Root cause:** `set_halted` ran after `close_all_strategy_positions`.
- **Consequences:** a crash or outage mid-liquidation could restart an
  un-halted strategy that re-entered.
- **Files:** `strategies/common.py` (`fire_kill_switch`).
- **Correction:**
  - The halt is persisted first.
  - Every later cycle, including after a restart, retries the follow-up
    liquidation.
  - An ambiguous sale is found by client order id instead of being sent
    again.
- **Tests:**
  - `test_kill_switch_liquidation_interrupted_by_an_outage_completes_after_restart`;
  - `test_kill_switch_confirmation_survives_a_broker_outage_and_fires_after_it`;
  - `test_recovery_during_the_outage_cancels_the_pending_confirmation`.
- **Limitations:**
  - M-4 is still open: the kill switch does not cancel this strategy's open
    buy orders.
  - The confirmation streak spans an outage (policy P-6).

#### F-11 High: partial fills booked at the wrong price; bookings not idempotent; invalid numbers accepted

- **Discovered by:** reproduced. On `c99c4d0`, 2 @ 100 then 3 @ 110 booked
  $518.00 at $103.60 instead of $530.00 at $106.00.
- **Status:** fixed.
- **Root cause:**
  - The increment was priced at the cumulative average instead of the
    incremental price.
  - No compare-and-set existed between reading an order and booking it.
  - Broker numbers were not validated.
- **Consequences:**
  - Wrong cost basis and realized P&L on every multi-fill order.
  - Double booking under concurrent or repeated reconciliation.
  - NaN in the ledger.
- **Files:** `core/execution.py`, `core/portfolio.py` (`apply_fill`:
  `BEGIN IMMEDIATE`, `expected_filled_qty` compare-and-set,
  `FillAlreadyApplied`, finite checks).
- **Correction:**
  - Increment price = (cum_qty × cum_avg − booked_qty × booked_avg) / Δqty.
  - Contradictory or decreasing cumulative reports leave the order open as
    `inconsistent_fill`.
  - Unreadable numbers book nothing.
- **Tests:**
  - `tests/test_fourth_pass_fills.py` (22), including 6 concurrent threads and
    a stale snapshot;
  - `test_restart_between_partial_fills_books_each_increment_once`.
- **Limitations:** an `inconsistent_fill` order needs an operator
  (`tools/reconcile_order.py`).

#### F-12 Low: VIX fetched on every call, values unvalidated

- **Discovered by:** code.
- **Status:** fixed.
- **Files:** `models/regime_detector.py`.
- **Correction:**
  - A successful VIX is cached for 30 minutes.
  - A failure is retried after 5 minutes.
  - Non-finite or non-positive values are rejected.
  - A stale VIX is never served beyond 30 minutes (policy P-4).
- **Tests:**
  - `test_vix_cached_on_success_and_failure_backs_off`;
  - `test_vix_rejects_invalid_values`.

#### F-13 Medium: retraining published models trained on incomplete data; accuracy None raised

- **Discovered by:** code.
- **Status:** fixed.
- **Root cause:**
  - A ticker whose download failed was silently dropped from training.
  - `print(f"{accuracy: .2%}")` raised `TypeError` after publishing when there
    was no test split.
  - One strategy's failure aborted the other's retrain.
- **Files:** `models/train.py` (`training_completeness`, `_fmt_accuracy`),
  `models/retrain.py`, `data/polygon_fetcher.py`.
- **Correction:**
  - Publish only when every configured ticker has at least
    `MIN_TRAINING_ROWS_PER_TICKER` (200) usable rows. Otherwise the previous
    verified model stays in place.
  - Retraining is per strategy, isolated, and returns a result per strategy.
  - Historical fetch skips a failing ticker and stops on shutdown.
- **Tests:**
  - `test_incomplete_training_data_publishes_nothing_and_keeps_the_model`;
  - `test_training_completeness_rules`;
  - `test_accuracy_none_does_not_raise_after_publish`;
  - `test_one_strategy_failing_does_not_stop_the_other_retrain`;
  - `test_historical_fetch_skips_a_failing_ticker_and_stops_on_shutdown`.

  `test_infra_models.py::test_train_and_save_publishes_with_metadata` now
  trains on every ticker.
- **Limitations:**
  - Policy P-2 applies: the 200-row rule is a new gate.
  - M-7 (a promotion gate on model quality) is still open.

#### F-14 Low: a database locked at startup killed the strategy thread

- **Discovered by:** code.
- **Status:** fixed.
- **Correction:**
  - `ensure_strategy_state` at startup retries classified storage-busy errors
    with backoff.
  - A storage-busy error inside a cycle is DEGRADED, not a fault.
  - The storage outage is closed again once cycles complete (see F-17).
- **Tests:** `test_database_locked_by_a_backup_degrades_and_recovers`.

#### F-15 Medium: setup.sh broke in uv venvs; the pinned non-RL install needed the torch index; env files reached the image

- **Discovered by:** code + reproduced in a fresh uv venv + Docker build.
- **Status:** fixed.
- **Root cause:**
  - `python -m pip` fails in a pip-less uv venv.
  - `--pinned` without `--with-rl` still installed torch and kept
    `--extra-index-url download.pytorch.org`. When that host is unreachable,
    pip retried it for every package.
  - `.dockerignore` and `.gitignore` excluded `.env` but not
    `.env.production` and similar.
- **Files:** `setup.sh`, `.dockerignore`, `.gitignore`.
- **Correction:**
  - pip is bootstrapped inside a venv only (`ensurepip`, else
    `uv pip install pip`). System Python is refused.
  - The non-RL pinned install filters the RL pins and the torch index.
  - `.env.*` and `*.env` are excluded, except `.env.example`.
- **Tests:**
  - `test_setup_script_bootstraps_pip_only_inside_a_venv`;
  - `test_secret_env_files_never_reach_the_image_or_git`;
  - a manual run in a fresh uv venv;
  - a variant image build (x86_64, no RL), see `FOURTH_PASS_VALIDATION.md` §7.
- **Limitations:** the real Dockerfile's `--with-rl` path was not built here,
  because download.pytorch.org is unreachable from this environment.

#### F-16 Low: the dashboard showed DEGRADED and FAULT as "Disconnected"

- **Discovered by:** code.
- **Status:** fixed.
- **Files:** `dashboard/status.py` (new), `dashboard/streamlit_app_v2.py`,
  `tools/healthcheck.py`.
- **Correction:**
  - A pure status mapping: DEGRADED is alive. A FAULT stays "FAULT" even when
    stale.
  - The healthcheck report gains `degraded` and `fault` fields.
- **Tests:**
  - `test_dashboard_shows_degraded_and_fault_instead_of_disconnected`;
  - `test_healthcheck_degraded_is_alive_and_fault_goes_unhealthy_when_stale`.

  `test_infra_lifecycle.py::test_liveness_and_readiness_are_reported_separately`
  expects the new keys.
- **Limitations:** the Streamlit page itself was not rendered in a browser.

#### F-17 Low: status flipped RUNNING/DEGRADED every cycle during a market-data outage; storage outages never closed

- **Discovered by:** found by tool (`tools/outage_simulation.py --scenario
  data-only`).
- **Status:** fixed.
- **Root cause:**
  - In-cycle progress heartbeats always wrote RUNNING, while the end of the
    cycle wrote DEGRADED.
  - The `storage` and `external service` health trackers opened by
    `run_forever` were never marked recovered.
- **Consequences:**
  - A flickering dashboard during a Polygon outage.
  - After a recovered database lock, the open tracker would have kept
    in-cycle status DEGRADED.
- **Files:** `strategies/common.py`.
- **Correction:**
  - Progress heartbeats write DEGRADED while any service is failing.
  - A completed cycle closes the storage and external-service trackers and
    logs "RECOVERED".
- **Tests:**
  - `test_status_stays_degraded_through_a_market_data_outage`, which fails
    without the fix;
  - the strengthened `test_database_locked_by_a_backup_degrades_and_recovers`.

#### F-18 Low/Medium: non-JSON service replies and broken transfers were classified as internal faults

- **Discovered by:** the second-pass self-review, by probing
  `classify_exception` with the errors a degraded network actually produces.
- **Status:** fixed.
- **Root cause:** `classify_exception` did not recognise three external
  failures:
  - `requests.exceptions.JSONDecodeError`, raised when a captive portal,
    proxy or provider error page returns HTML instead of JSON;
  - `requests.exceptions.ContentDecodingError`, raised on a corrupted
    compressed body;
  - `http.client.IncompleteRead`, raised when a transfer is cut off.

  All three fell through to `None` (internal fault).
- **Consequences:** a real outage of this shape would have been reported as
  FAULT and counted towards the fault streak, instead of being treated as an
  outage with backoff and DEGRADED status. This is the same family of
  mistake as F-02, in the other direction.
- **Files:** `core/resilience.py`.
- **Correction:**
  - `ContentDecodingError` and `IncompleteRead` are classified as `network`.
  - A JSON decode error raised by `requests` (the exception class carries
    both `RequestException` and `JSONDecodeError` in its MRO) is classified
    as `server_error`.
  - A plain `json.JSONDecodeError` raised by project code stays an internal
    fault, so genuine parsing bugs remain detectable.
- **Tests:** `test_outage_and_fault_classification` (20 parametrized cases
  in `tests/test_fourth_pass_scenarios.py`). Exactly three cases fail
  against the pre-fix `resilience.py`: truncated body, bad gzip and captive
  portal HTML.

#### Test-harness safety (not a product defect)

The first version of a dashboard test imported `streamlit_app_v2.py`. That
module calls `get_api("stable").get_account()` at import time, so the test
made **three connection attempts to paper-api.alpaca.markets with
placeholder keys**. The environment's proxy refused all three, and no
credential existed to send.

Earlier, the existing suite already attempted fred.stlouisfed.org on every
run through `get_vix`.

Corrections:
- The logic moved into `dashboard/status.py`.
- `tests/conftest.py` now refuses every non-loopback connection and removes
  proxy variables.

Since then, full-suite runs show no outbound attempts.

### 15.3 Regression evidence

| | Result |
|---|---|
| Baseline at `c99c4d0` | 310 passed, 0 skipped |
| Final, pinned Python 3.11 venv (no torch) | **438 passed, 0 skipped, 0 deselected** (128 new tests in six files) |
| Unpinned core install (`setup.sh` in a fresh uv venv; pandas 3.1.2, numpy 2.4.6) | 425 passed; 1 failed and 2 collection errors, all pre-existing and caused by missing optional packages (gymnasium, vectorbt) (see validation §6) |
| Variant image of commit `6e2a145`, x86_64, no RL, `--network none` | 428 passed, 1 failed and 1 collection error (both need gymnasium, not installed in this variant), 1 skipped (needs a git checkout) |
| Pre-fix reproductions | 12/16 outage tests fail on `c99c4d0`; partial-fill cost $518.00 vs $530.00 |

### 15.4 Rejected and unverified hypotheses

These are detailed in `FOURTH_PASS_VALIDATION.md` §4. In short:

- **Rejected:**
  - "The watchdog timeout is too short." The timeout was right: the thread
    was silent, not slow.
  - "The SQLite database was corrupted." Both integrity checks passed.
  - "An order was duplicated or lost." Every position matched the broker,
    and no order was open.
  - "A memory problem." `OOMKilled=false`.
- **Unverified:**
  - Which provider returned the 18 HTTP 429s. Polygon is the most likely,
    because its 5/min free tier was shared by both strategies, sentiment and
    risk metrics, with immediate client retries. This needs the raw log
    lines, whose URLs name the host.
  - Whether the two strategies hit the watchdog in the order inferred. This
    also needs the raw logs.

### 15.5 Policy decisions for the owner (conservative defaults implemented)

| ID | Decision | Default implemented | Alternative |
|---|---|---|---|
| P-1 | Scope of the reconciliation gate | An unresolved or unverifiable order blocks **all** new entries of its strategy. A legacy order row with neither broker id nor client id blocks until released manually | Block only that symbol |
| P-2 | Training completeness | Publish only if every configured ticker has ≥ 200 usable rows | A minimum fraction of tickers |
| P-3 | Macro (SearXNG) failure | Returns CLEAR (unchanged behaviour), retried after 5 min | Treat as CAUTION |
| P-4 | Stale VIX | Never served beyond 30 min. After that, None (no VIX gate) | Serve the last value with a staleness flag |
| P-5 | `MAX_POSITION_SIZE` | A sizing target, not a fill cap: slippage can exceed it slightly (the Dec 18 AAPL, MSFT and DIA fills) | Enforce on fills |
| P-6 | Kill-switch confirmation across an outage | The pending streak is kept through an outage, neither advanced nor reset. The confirming reading after it is broker-corroborated | Reset the streak after an outage |
| P-7 | Docker restart policy | Use the repository's `restart: unless-stopped`. run.py bounds its own restarts | A Docker-side `on-failure:N` cap (see validation §8) |
| P-8 | Unbookable or contradictory broker fill (independent review R2) | **Decided by the owner and implemented (`6792f07`, see §15.7).** The strategy-wide entry block is kept. A dispute has a durable record with the original evidence and an append-only evidence log. Nothing but consistent broker evidence or an audited operator resolution ends it; the release tool refuses a disputed order outright. Follow-up (§15.8): the engine and the planner share one set of status and quantity rules, only a final report clears a dispute, and a buy correction after a partial exit is split from the ledger's average-cost history | (decided) |
| P-9 | Dashboard binding and §10 step 6 (independent review) | **Decided by the owner and implemented (`ce1f8db`, see §15.7).** The compose file publishes `127.0.0.1:8501:8501`; Streamlit still listens on `0.0.0.0` inside the container. Access is by SSH tunnel or Tailscale (`docs/REMOTE_ACCESS.md`). §10 step 6 (activation) runs only with owner approval after steps 0–5 (staging, §15.8 item 4) pass on the physical host | (decided) |

### 15.6 Remaining risks after the fourth pass

- **Nothing here was run against Alpaca, Polygon, the Acer V7 or ARM64.**
  All outage behaviour is from simulation with fakes.
- The 5/min Polygon rate and the 150/min Alpaca rate are assumptions.
- `harden_client` and `get_client` depend on private SDK internals. They are
  guarded, but an SDK upgrade will stop the bot until reviewed.
- A genuinely hung main thread, or an OS-level DNS stall longer than the
  timeouts, is still handled only by the watchdog exit. Plain Docker does not
  restart an *unhealthy* container.
- Still open from earlier passes:
  - H-3: kill-switch tightness sign-off;
  - H-4: reset-tool default;
  - M-4: the kill switch does not cancel open orders;
  - M-5: late-fill P&L is missing from `trades`;
  - M-7: the retrain promotion gate.

### 15.7 Owner policies P-8 and P-9 (decided 2026-12-19)

Branch `claude/independent-review-fixes`. The owner decided both policies
after an independent reviewer had re-run the 538 tests and the six outage
simulations at `4284799`. The reviewer also supplied six acceptance tests
(`tests/test_owner_policies.py`, committed unchanged in `b73ca9b`, sha256
`c47c9a1f7862159d...`). Run unchanged on `4284799`: **5 failed, 1 passed**
(the passing one is the control). After the two commits below: **6 passed**.

#### P-8: contradictory fills (`6792f07`)

The defect the acceptance tests showed, on `4284799`:
- A price dispute (2 shares booked at $100, then a final report at $101) was
  released by `release_order_manually` because the quantities matched. The
  $2 difference disappeared.
- A later broker "order not found", a report without a price, or a timeout
  followed by "not found" overwrote the disputed status. That erased the
  only trace of the discrepancy and freed the strategy's entries.

The policy as implemented:

1. **Entry blocking is unchanged.** A disputed order (`inconsistent_fill`)
   blocks every new entry of its strategy.
2. **A dispute has a record of its own.** `fill_disputes` holds the booked
   figures and the broker's figures at the moment of the dispute (the
   original evidence). `fill_dispute_evidence` is an append-only log of every
   later observation: `broker_report`, `not_found`, `lookup_failed`,
   `operator`. A consecutive identical observation increments `times_seen`
   instead of adding a row, so an outage cannot flood the table. One open
   dispute per order is enforced by a unique partial index.
3. **Only two ways out.**
   - *Automatic (`resolved_auto`).* The broker reports a final status whose
     quantity and average price agree with what is booked (within the
     existing price-revision tolerance), or a consistent fill that can be
     booked now. (§15.8 items 1–2 tightened this: a consistent final report
     only, under the same status and quantity rules as the manual planner.) It is booked once, in the same transaction that closes the
     dispute. A RECONCILE `dispute_resolved` journal row is written.
   - *Manual (`resolved_manual`).* `python -m tools.reconcile_order resolve`
     (procedure in `docs/DEPLOYMENT.md`, "Resolving a disputed fill").
   `update_order` cannot set or leave the disputed status (it has to go
   through `mark_disputed`), and `release_order_manually` refuses a disputed
   order whatever quantity is given. Not-found, missing price, lookup
   failures and restarts add evidence and leave the order disputed.
   After an hour, a dispute raises a `FILL DISPUTE UNRESOLVED` alert (repeated
   every 6 h). It points to the resolution procedure, not to a release
   (`d2ccdad`).
4. **The manual resolution is audited and never a write-off.**
   - It is a dry run unless `--confirm` is given, and it needs `--operator`
     and `--note`.
   - The operator states the order's final status, quantity and average
     price from the broker's own fill record.
   - The figures must match the last recorded broker report. If the broker
     has since corrected them, `--evidence-differs` is required, and the
     resolution records that.
   - It refuses:
     - a non-final status;
     - more shares than requested;
     - "filled" with less than the full quantity;
     - "rejected" with shares;
     - a fill without a price;
     - fewer shares than booked (it never un-books);
     - a sell beyond the ledger;
     - a buy correction larger than the cost still held.
   - In one transaction it updates the order (a compare-and-set on the
     disputed row, so a concurrent automatic resolution wins) and the
     position. It moves cash by the exact dollar difference and writes a
     `DISPUTE_RESOLUTION` ledger event with the before and after figures.
     It adds an `operator` evidence row and closes the dispute with who,
     why and the adjustments.
   - The original evidence row is never changed.
   - For a buy, a cost correction goes into the cost basis of the shares
     still held, or is realized if they have been sold. For a sell, the
     proceeds correction is realized. (Superseded by §15.8 item 3: after a
     partial exit, the correction is split from the ledger's average-cost
     history.)
5. **Protective exits are kept, without duplicates.** A sell may proceed
   while the strategy has a disputed buy of that symbol only when the broker
   has reported that buy final or has no record of it. Such a buy can no
   longer fill, and the dispute concerns cost or unbooked shares, never the
   booked ones. A disputed buy that may still fill, or a disputed sell,
   still blocks sells of the symbol. The sell itself goes through the
   existing reservation and booking checks, so it cannot exceed the ledger
   or be booked twice.

**Schema change.** `SCHEMA_VERSION` goes from 1 to 2. It is additive: two
new tables and two indexes, created by the existing migrate step in one
transaction. No existing column or row is changed. A row already marked
`inconsistent_fill` under version 1 gets its dispute record on the next
observation, or at manual resolution. Its reason says that the record was
created late.

**Migration risks.**
- *Rollback.* Code from before this commit raises `SchemaTooNew` on a
  version-2 database and refuses to run. Rolling back means restoring the
  pre-migration backup and losing any trading after it, or running the new
  code. There is no down-migration.
- *Order of start.* The read-only dashboard raises `SchemaNotReady` until
  the migrate service has run, as for version 1.
- *One writer.* The migration takes the database's write lock. The
  existing rule stands: never two writers on one database.

**Tests.**
- `tests/test_p8_fill_disputes.py`: 31 tests. They cover persistence of the
  evidence through not-found, lookup failures and status transitions;
  restarts in four separate interpreters during a dispute; automatic
  recovery; manual price and unbooked-fill corrections for buys and sells;
  every refusal (each leaves every row unchanged); a crash in the middle of a
  resolution (all rolled back); a race with an automatic resolution;
  protective exits; the alert for a long-running dispute; and the version-1
  to version-2 migration.
- Negative checks:
  - With the P-8 code of `6792f07` removed, 25 of the first 28 tests fail,
    and the 3 controls pass.
  - With only the exit exemption disabled, the protective-exit test fails.
  - The 3 alert cases all fail without the alert change, and the same-pass
    case also fails without the status hand-over.
- Two existing tests changed, both from deliberate changes:
  - `tests/test_infra_storage.py` compared the schema version with the
    literal 1; it now uses `SCHEMA_VERSION`.
  - The earlier review test that allowed a release matching the booked
    quantity now asserts that every release of a disputed order is refused.
    That is the P-8 decision.

#### P-9: dashboard binding (`ce1f8db`)

- `docker-compose.yml` publishes the dashboard as `127.0.0.1:8501:8501`.
  Docker's own port publishing bypasses ufw, so loopback is the only safe
  binding for a dashboard without authentication.
- Streamlit still listens on `0.0.0.0:8501` inside the container, which
  Docker's port forwarding needs. The container health check uses
  `127.0.0.1` inside the container.
- `docs/REMOTE_ACCESS.md` documents:
  - binding checks;
  - SSH tunnels, including Windows;
  - Tailscale (SSH over the tailnet, or `tailscale serve`, never `funnel`);
  - notes for the Acer V7, Azure (Bastion tunnel, no NSG rule for 8501)
    and a future Oracle host;
  - troubleshooting.
- `FOURTH_PASS_VALIDATION.md` §10 step 6 runs only when the owner has
  approved it **and** steps 1–5 have passed on the physical host.
- Two new tests in `tests/test_infra_compose.py` check that no service
  publishes beyond loopback and that the dashboard still listens and is
  health-checked inside the container.

**Not validated:** no image was built and no container started.
`docker compose config` was checked on a scratch copy. Nothing ran on the
Acer V7, Azure, Oracle, ARM64 or against a real broker. The dispute
procedures were exercised only against FakeAlpaca and temporary databases.

### 15.8 P-8 follow-up (review of `b931d81`, 2026-12-20)

Branch `claude/independent-review-fixes`. A further independent review of
`b931d81` found three defects in the P-8 implementation and one in the
deployment guide. It supplied `tests/test_p8_followup.py`, committed
unchanged in `059cab6` (sha256 `ebc085602d1a3910...`). Run unchanged:

| Code | Result |
|---|---|
| `b931d81` | **9 failed, 1 passed**. The pass is the control. Failures: `test_inconclusive_status_does_not_clear_a_price_dispute` (4 cases), `test_contradictory_status_and_quantity_never_book` (4), `test_price_correction_after_selling_one_of_two_shares` (1) |
| `7126222` | **10 passed** |

The 22 original probes and the six policy tests are unchanged and pass.

#### 1. One set of fill-report rules (`7126222`)

**Before.** The engine's check (`_fill_contradiction`) caught only three
cases: an unreadable quantity, more than requested, and "filled" with
nothing. A 5-share order reported "filled" with 2, or "rejected" with 2:
- booked 2 shares;
- spent $200;
- flagged nothing for review.

The reply to the submission and every later reconciliation behaved the
same way. The manual planner refused the same report.

**After.** `portfolio.fill_report_problem(status, filled_qty, requested_qty)`
is the one rule. These use it:
- the reply to a submission;
- every reconciliation;
- the manual planner, which keeps its refusal messages word for word.

The rule:
- the quantity must be readable;
- never more than requested;
- "filled" means the whole requested quantity;
- "rejected" means nothing filled.

The rounding tolerance is `max(1e-9 * max(1, requested), 1e-6 * requested)`.
For a 5-share order, 4.999999 and 5.000004 are accepted, while 4.99 and 5.01
are not.

A contradictory report:
- books nothing;
- keeps the order's reservation and the evidence;
- marks the order `inconsistent_fill`;
- blocks the strategy's entries.

This applies to buys and sells. Partial fills (`partially_filled`, or
`canceled` / `expired` with part filled) are unchanged.

#### 2. Conclusive evidence before a dispute is cleared (`7126222`)

**Before.** With no new quantity, a report that repeated the booked figures
cleared the dispute whatever its status. Each of these ended a price dispute
as `resolved_auto`:
- a stale `partially_filled` snapshot;
- an unrecognised status;
- "filled" or "rejected" with 2 of 5.

**After.**
- *No new quantity.* A dispute is cleared only by all of the following:
  - a final status (`filled`, `canceled`/`cancelled`, `expired`,
    `rejected`);
  - a quantity consistent with the order (item 1);
  - the booked quantity;
  - when anything is booked, the booked average price.

  Anything else is added to the evidence; a consecutive repeat increments
  `times_seen`. The order stays disputed, reserved and blocking.
- *A genuine new fill on a disputed order.* It is still booked: it is
  neither suppressed nor left unbooked. If the report is not final,
  `apply_fill` keeps the order disputed in the same transaction:
  - it creates the dispute record first if a legacy row lacked one;
  - it adds the evidence "booked N more from a non-final report";
  - the unfilled balance keeps its reservation and entries stay blocked.

  A later final report that agrees closes the dispute once.
- The history survives restarts. In a test, a non-final report books 3 of
  5 shares. The dispute stays open and the unfilled 2 shares ($200) stay
  reserved. After a restart, the final report resolves the dispute once,
  with a three-entry evidence history.
- Protective exits of settled disputed buys are unchanged. A stale report
  does not block the exit.
- The valid final `canceled` report (the reviewer's control) still resolves
  once.

#### 3. A buy's price correction is allocated from the ledger's average-cost history (`7126222`)

**Before.** A manual buy correction went entirely into the cost of the
shares still held. Example: 2 bought @ 100, 1 sold @ 80, then the broker's
final report is 101. The result was:
- position 1 @ 102;
- realized P&L 0;
- cash −2.

The −$1 carried by the share already sold landed on the share still held.

**After.** Position 1 @ 101, realized −1, cash −2. Dry run, ledger,
journal and position agree. The planner (`_buy_correction_allocation`)
works as follows:
- It finds the order's FILL events by broker order id. Their count, sum
  and cost must match what is booked.
- It replays every ledger event of the symbol from the order's first fill,
  using average-cost accounting, twice:
  - as booked;
  - with the order's fills at the corrected price.
- The replay as booked must reproduce every recorded `qty_before`,
  `qty_after` and `avg_entry_before`, and must end at the current position.
- The difference between the two replays splits the correction:
  - the part carried by shares sold since goes to realized P&L;
  - the rest goes to the cost of what is held.
- A conservation check guards the result. The planner never uses the
  present quantity alone.
- Unbooked shares of a buy are added at the broker's price. A buy needs
  no allocation for them, unless a sale or a non-fill quantity change came
  after submission; then it refuses.
- A sell's proceeds correction stays fully realized. Unbooked sold shares
  refuse if a purchase, an adoption or a non-fill quantity change came
  after the sell was submitted, because their cost basis is then unknown.

**Refusals.** These leave everything unchanged and the dispute open, with a
specific message ending "The correction cannot be allocated reliably, so
nothing was changed and the dispute stays open: resolve it with the owner":
- no broker order id;
- fill events that do not match the booking;
- a gap in the recorded quantities, or a tampered recorded average;
- a write-off, an earlier dispute resolution or any other non-fill event
  after the order's fill;
- a history that does not end at the current position;
- unbooked shares around a sale (see above).

**Atomicity and competing writers.**
- `resolve_fill_dispute` now writes the RECONCILE journal row in its own
  transaction. `core.logger.log_trade` gained an optional `conn` argument
  for this. A crash before the journal row rolls back everything, and a
  retry applies once.
- `tools.reconcile_order resolve --confirm` passes the plan it printed. The
  resolution recomputes the plan inside the write transaction and refuses
  if any figure differs, for example after a sale booked in between.
- The existing compare-and-set on the disputed row makes two racing
  resolutions apply once.
- A sale and a resolution give the same result in either order. The racing
  test injects seeded jitter and asserts that both orderings occurred.

#### 4. Deployment guide

`FOURTH_PASS_VALIDATION.md` §10 still fetched and checked out
`claude/cool-curie-rv9ccr`. It now:
- deploys a reviewed commit of `claude/independent-review-fixes` by its full
  ID, and verifies the ID's ancestry before the build;
- separates staging from activation:
  - *staging* (steps 0–5): a separate worktree, an image tagged
    `singhquant:staged`, tests and simulations without network or `.env`,
    and the upgrade rehearsed on an independent copy of a verified schema-1
    backup;
  - *activation* (step 6, still gated): stop every writer, take a final
    verified schema-1 backup, check out the reviewed commit, retag the
    tested image, migrate, start;
- handles the older manually started dashboard holding 127.0.0.1:8501;
- keeps the dashboard loopback-only.

§13 restores from the final backup and the retained old image. It starts
only the old bots, never the old compose dashboard, which publishes 8501 on
every interface. The guide's
database steps were run offline on a schema-1 file written by the old code,
with the six December 18 fills:
- the backups verified and stayed at schema 1;
- the copy migrated twice;
- the comparison printed `definition changed: none` and
  `rows changed: none`.

#### Tests and evidence

- `tests/test_p8_followup_fixes.py`, 63 tests. They cover:
  - contradictory buys and sells at submission and at reconciliation;
  - partial and complete controls for both sides;
  - rounding;
  - the same verdict from the automatic and manual rules over a status ×
    quantity table;
  - kept reservations and blocked entries;
  - the non-final fill across a restart;
  - a counted stale history;
  - protective exits;
  - the allocation:
    - up and down, with none, one or all shares sold;
    - older holdings;
    - a later purchase;
    - unbooked shares;
  - refusals that change nothing;
  - a sale and a resolution in either order, and racing;
  - two racing resolutions;
  - a stale dry run;
  - a crash before the journal row, then a retry;
  - a version-1 copy with the six December 18 fills, migrated twice, with
    every historical row unchanged.
- On `b931d81`'s code, 30 of them fail and the 33 controls pass.
- With only the item-2 check disabled, 5 of its tests fail. With only the
  shared rule disabled, 10 fail.
- No existing test was changed.
- Full suite in the pinned venv: **650 passed** (577 + 10 + 63). No stray
  `trades.db`.
- All six outage simulations pass with no watchdog failure and no order
  while the broker was unreachable. Maximum heartbeat ages are identical to
  milestones 7 and 8 (stable/risky1: dec18 299.1/293.2 s, week
  300.0/300.0 s, flapping 274.0/287.0 s, against 1800 s).

**No schema change.** `SCHEMA_VERSION` stays 2, and no table, column or
index was added.

**Unchanged:**
- strategy signals, budgets, model features, risk thresholds;
- paper-only defaults and live-trading safeguards;
- the 1800 s watchdog.

**Remaining limitations.**
- Every broker behaviour is from FakeAlpaca. How real Alpaca labels a
  partial fill, reports a price correction or rounds fractional quantities
  is not verified.
- The 1e-6 relative tolerance fails closed. A broker quantity off by more
  than that, for example through fee-adjusted fractional quantities, is
  disputed and needs a manual resolution.
- A buy correction refuses when the symbol's history after the fill holds a
  write-off, an earlier dispute resolution or another non-fill event, or a
  record that does not replay. So does a buy with unbooked shares around a
  sale. These need an owner decision; nothing is guessed.
- Nothing ran in Docker, on the Acer V7, Azure, Oracle or ARM64, or against
  a real account. §10 step 6 stays gated.

---

## Appendix A: analysis scripts used on the export

```python
import pandas as pd
df = pd.read_csv("2026-09-14T16-57_export.csv", index_col=0)
df["ts"] = pd.to_datetime(df["timestamp"]); df = df.sort_values("ts").reset_index(drop=True)
df["date"] = df.ts.dt.date

# counts, reasons, PnL completeness, kill switches, symbols shared by strategies
df.groupby(["strategy", "action"]).size().unstack(fill_value=0)
df[df.action == "SELL"].groupby(["strategy", "reason"]).size()
df[df.action == "SELL"].groupby("reason")["pnl"].apply(lambda x: x.isna().mean())
df[df.action == "KILL_SWITCH"]
m = df[df.action.isin(["BUY", "SELL"])].groupby("asset")["strategy"].nunique(); m[m > 1]

# unit check: SELL quantity / shares bought since the previous SELL / logged price ~ 1.0 means dollars
rows = []
for (s, a), g in df[df.action.isin(["BUY", "SELL"])].groupby(["strategy", "asset"]):
    held = 0.0
    for _, r in g.iterrows():
        if r.action == "BUY": held += r.quantity
        elif held > 0:
            rows.append(dict(strategy=s, asset=a, ratio=(r.quantity / held) / r.price)); held = 0.0
pd.DataFrame(rows).groupby("strategy").ratio.describe()

# churn: gaps between consecutive trades, holding time, distinct prices per day
t = df[df.action.isin(["BUY", "SELL"])].sort_values("ts")
t.groupby(["strategy", "asset"]).ts.diff().dt.total_seconds().div(60).groupby(t.strategy).describe()
t.groupby(["strategy", "asset", "date"]).price.nunique().describe()

# dust top-ups and phantom buys
b = df[df.action == "BUY"].assign(notional=lambda x: x.price * x.quantity)
((b.strategy == "stable") & (b.notional < 5)).sum()
```
