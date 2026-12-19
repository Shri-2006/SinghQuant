import os
from dotenv import load_dotenv

load_dotenv()

#discord notification setup
DISCORD_WEBHOOK_URL=os.getenv("DISCORD_WEBHOOK_URL","")

# ---------------------------------------------------------------------------
# PAPER TRADING SAFETY
#
# SinghQuant is a paper-trading system. Every strategy is paper by default and
# the broker wrapper (paper_trading/alpaca_paper.py) refuses to build a live
# client unless BOTH of the following are true:
#   1. PAPER_MODE[strategy] is False, and
#   2. the environment variable SINGHQUANT_ALLOW_LIVE_TRADING is set to the
#      exact string "I_UNDERSTAND_REAL_MONEY".
# The audit found risky2 had been left pointed at the live endpoint
# (PAPER_MODE["risky2"] = False); see ENGINEERING_AUDIT.md issue C-01.
# ---------------------------------------------------------------------------
PAPER_MODE={
    "stable":True,
    "risky1":True,
    "risky2":True,
}
LIVE_TRADING_OPT_IN_VALUE = "I_UNDERSTAND_REAL_MONEY"
ALLOW_LIVE_TRADING = os.getenv("SINGHQUANT_ALLOW_LIVE_TRADING", "") == LIVE_TRADING_OPT_IN_VALUE

#Alpaca Details
ALPACA_API_KEY=os.getenv("ALPACA_API_KEY")
ALPACA_SECRET_KEY=os.getenv("ALPACA_SECRET_KEY")
#if PAPER_MODE=true then this is active, else its to live url
ALPACA_PAPER_URL ="https://paper-api.alpaca.markets"
ALPACA_LIVE_URL="https://api.alpaca.markets"

# Optional per-strategy Alpaca credentials. If set, that strategy uses its own
# (paper) account, which is the strongest possible isolation between bots.
# When not set, all strategies share ALPACA_API_KEY / ALPACA_SECRET_KEY and
# isolation is provided by the strategy-level ledger in core/portfolio.py.
ALPACA_KEYS_PER_STRATEGY = {
    s: (os.getenv(f"ALPACA_API_KEY_{s.upper()}") or ALPACA_API_KEY,
        os.getenv(f"ALPACA_SECRET_KEY_{s.upper()}") or ALPACA_SECRET_KEY)
    for s in ("stable", "risky1", "risky2")
}

#Polygon details for stocks and etf
POLYGON_API_KEY=os.getenv("POLYGON_API_KEY") #now will also be for crypto
POLYGON_API_KEY_RISKY1 =os.getenv("POLYGON_API_KEY_RISKY1", POLYGON_API_KEY)
POLYGON_API_KEY_RISKY2=os.getenv("POLYGON_API_KEY_RISKY2", POLYGON_API_KEY)

#KRAKEN for Crypto bot- Invalid due to geolocation restrictions.
#KRAKEN_API_KEY=os.getenv("KRAKEN_API_KEY")
#KRAKEN_SECRET_KEY=os.getenv("KRAKEN_SECRET_KEY")

#Allocation of capital, basically starting funds.
# These are NOTIONAL budgets per strategy inside one shared paper account. The
# strategy-level ledger (core/portfolio.py) enforces them: each strategy's
# equity = its own cash budget + its own positions marked to market.

CAPITAL ={
    "stable":1000.00,
    "risky1": 200.00,
    "risky2": 200.00,
}

#Max position size of each bot (dollars per symbol)
MAX_POSITION_SIZE ={
    "stable": (CAPITAL["stable"]*.2),
    "risky1": (CAPITAL["risky1"]*.25),
    "risky2":(CAPITAL["risky2"]*.25)
}

#Emergency Kill switches (drawdown from STRATEGY peak equity)
MAX_DRAWDOWN={
    "stable":(-.15), #15 percent loss= stop
    #30 percent loss = stop
    "risky1":(-.3),
    "risky2":(-.3)
}

# The kill switch only fires after this many CONSECUTIVE critical readings.
# A single bad equity value from the broker (or a paper-account reset) must not
# liquidate everything on its own. See ENGINEERING_AUDIT.md issue C-03.
KILL_SWITCH_CONFIRMATIONS = 2

# An equity reading that moves more than this fraction from the previous
# reading in one cycle is treated as suspect and not acted on until confirmed.
EQUITY_MAX_STEP_CHANGE = 0.5


#assets to invest in
#adjust stable assets to include whichever you want to invest in, it can't be populated like the risky1 because its supposed to be stable
STABLE_ASSETS = ["SPY", "QQQ", "AAPL", "MSFT", "DIA", "IWM","SAP","AMZN"]
#Risky1 will be modified by ML model so its dynamically changing
RISKY1_ASSETS=["NVDA","AMD","TSLA","META"]
#risky2 is in crypto and i don't reallyy know what to do for making it "risky", the X is for polygon prefix of crypto
RISKY2_ASSETS = ["X:BTCUSD","X:ETHUSD","X:SOLUSD","X:AVAXUSD","X:LINKUSD","X:ADAUSD","X:XRPUSD","X:DOGEUSD"
]

STRATEGY_ASSETS = {
    "stable": STABLE_ASSETS,
    "risky1": RISKY1_ASSETS,
    "risky2": RISKY2_ASSETS,
}

#Retraining of model occurances in days
RETRAIN_INTERVAL_DAYS=3


FEATURE_FLAGS={
    "risky2_enabled":False #when false, risky2 model simply doesn't run. when true, risky2 model runs. meant because its still being built as of this moment and is wasting resources.
}


#adding per trade stop loss to prevent individual stocks from tanking the overall performance of the strategy.

STOP_LOSS_PER_TRADE={
    "stable":.05,#if a stock moves 5%...thats a problem
    "risky1": .08,#somewwhat volatile, should get some room
    "risky2":.12#crypto gets a heck of alot more room because it is well...insane
}

WARNING_DRAWDOWN={
    "stable":-.07,"risky1":-.15,"risky2":-.15 #half of the killswitch should be good for a warning (where it will start reducing how much of the position is held).
}
#ATR is the normal volatility for threshold scaling. if live atr exceeds limit the kill switch threshold wides to avoid being triggered by regular noise while if below threshold will tighten to protect capital and profit.
#ATR is average true range, which measures how the asset price changes on average per day. it checksvolatility by looking at the biggest high minus low, high minus previous close, low minus previous close, then gets average over 14 days.
# UNITS: these baselines are FRACTIONS OF PRICE (0.015 = 1.5% of price per day).
# The ATR produced by core/features.py is in price units (dollars), so callers
# must divide by price first (metrics.risk_manager.atr_as_fraction). See
# ENGINEERING_AUDIT.md issue H-01.
ATR_BASELINE={
    "stable":0.015,"risky1":.025,"risky2":.045#-1.5 daily atr can be normal for etfs, 2.5 is normal for regular stocks and 4.5 for crypto should be fine.
}

# Anti-churn (see ENGINEERING_AUDIT.md issue H-02).
# Discretionary (non-emergency) exits are only allowed once at least this many
# seconds have passed since the position was opened. Emergency exits (stop
# loss, portfolio critical, kill switch) ignore this.
MIN_HOLD_SECONDS = {
    "stable": 0,
    "risky1": 0,
    "risky2": 1800,
}
# Stable/risky1 trade on daily bars; the system may act at most once per
# symbol per bar, and never re-enter on the bar it just exited.
# Third pass (T-07): risky2 also acts once per bar. Its PPO policy observes its
# own position, so on a static daily bar it can legitimately answer BUY when
# flat and SELL when long, which is a guaranteed oscillator bounded only by the
# 30-minute hold (2,700 round trips in the export). One action per bar is also
# the training semantics: the environment steps once per bar.
ONE_ACTION_PER_BAR = {
    "stable": True,
    "risky1": True,
    "risky2": True,
}

# Mark-price validation (third pass T-06). A mark that moves more than
# MARK_MAX_STEP_CHANGE from the last accepted mark for that symbol, or a bar
# older than STALE_BAR_MAX_DAYS, is only accepted if an independent broker
# quote agrees within MARK_CROSSCHECK_TOLERANCE. Otherwise the broker quote is
# used when available, and the reading is "suspect" when it is not.
MARK_MAX_STEP_CHANGE = 0.5
STALE_BAR_MAX_DAYS = 5
MARK_CROSSCHECK_TOLERANCE = 0.10

# Seconds to wait for a market order to fill before treating it as pending.
ORDER_FILL_TIMEOUT_SECONDS = 20

# Only top up an existing position when it is below this fraction of its
# target size. The exported trade log showed 143 of stable's 239 BUY rows were
# sub-$5 "dust" top-ups fired every cycle as prices drifted (audit issue H-02).
MIN_TOPUP_FRACTION = 0.10


#working on new dashboard below Week 7
STRATEGY_COLORS={ ## gained from LLM, wasn't sure how to implement this on my own
    "stable": "#4A90D9",
    "risky1": "#E67E22",
    "risky2": "#9B59B6"
}

# A full cycle takes 4 tickers x 20 s + 60 s (risky1) up to 8 x 20 s + 60 s
# (stable), so the old value of 60 s marked healthy bots as DISCONNECTED.
HEARTBEAT_STALE_SECONDS = 600

# Remediation R-1 (owner decision D2): alerting only, NOT a risk threshold.
# A "suspect" risk reading (broker state unknown) blocks new entries and the
# kill switch for that cycle. After this many consecutive suspect cycles an
# alert is sent, then repeated every SUSPECT_ALERT_REPEAT_CYCLES cycles. No
# position is liquidated because of an API outage.
SUSPECT_ALERT_AFTER_CYCLES = 3
SUSPECT_ALERT_REPEAT_CYCLES = 12

# Phase 2 I-3: an unavailable or invalid model is alerted when first seen and
# again every MODEL_ALERT_REPEAT_SECONDS while it persists (alerting only).
MODEL_ALERT_REPEAT_SECONDS = 6 * 3600

# Phase 2 I-4: process lifecycle (operational settings, not risk thresholds).
PAUSED_HEARTBEAT_SECONDS = 300        # a market-closed sleep still writes a heartbeat this often
WATCHDOG_INTERVAL_SECONDS = 30        # how often run.py checks its strategy threads
WATCHDOG_HANG_SECONDS = 1800          # alive thread with no heartbeat for this long = hung
SHUTDOWN_GRACE_SECONDS = 45           # SIGTERM: time allowed for threads to finish (compose grants 60)
# Fourth pass F-03: unclean exits are counted by when they ENDED, over a window
# long enough to hold MAX_WATCHDOG_RESTARTS hang detections (each needs
# WATCHDOG_HANG_SECONDS). The old 3600 s window, counted by start time, could
# never hold more than two 30-minute hang exits, so neither SAFE MODE nor the
# restart budget was reachable by repeated hangs (December 18 incident).
CRASH_LOOP_WINDOW_SECONDS = 6 * 3600  # unclean exits that ENDED within this window are counted
SAFE_MODE_AFTER_UNCLEAN_EXITS = 3     # this many recent unclean exits -> persistent SAFE MODE (no new entries)
MAX_WATCHDOG_RESTARTS = 5             # beyond this many, a dead thread no longer exits the process (no endless loop)
FATAL_STARTUP_EXIT_DELAY_SECONDS = 300  # a fatal config error waits before exiting so restarts stay slow

# Fourth pass F-01/F-02: external-service outages (operational settings, NOT risk thresholds).
# A broker or market-data outage puts a strategy in a recoverable DEGRADED state:
# it keeps its liveness heartbeat fresh (chunked waits), retries with bounded,
# jittered exponential backoff, logs the first failure in full and then a summary
# every OUTAGE_LOG_REPEAT_SECONDS, and opens NO new entry until broker state has
# been reconciled again after the outage. Internal faults are NOT handled this way.
OUTAGE_BACKOFF_BASE_SECONDS = 60      # first retry after 30-60 s
OUTAGE_BACKOFF_MAX_SECONDS = 300      # never more than 5 min between attempts
OUTAGE_PROLONGED_SECONDS = 300        # a failure lasting this long is reported as an outage, not a blip
OUTAGE_LOG_REPEAT_SECONDS = 600       # repeated identical failures are summarised this often
OUTAGE_ALERT_AFTER_SECONDS = 900      # alert once per episode after this long, and again on recovery
INTERNAL_FAULT_BACKOFF_MAX_SECONDS = 600  # an internal fault retries at most this slowly (no liveness refresh)

# Fourth pass F-04: every external request has a connect and a read timeout. The
# Alpaca SDK (alpaca-trade-api 3.0.0) sets NONE, so a stalled connection could
# block a strategy thread forever. paper_trading/alpaca_paper.py (GuardedSession)
# and data/polygon_fetcher.py (the client's urllib3 pool) install these.
BROKER_CONNECT_TIMEOUT_SECONDS = 10
BROKER_READ_TIMEOUT_SECONDS = 30
MARKET_DATA_CONNECT_TIMEOUT_SECONDS = 10
MARKET_DATA_READ_TIMEOUT_SECONDS = 30
AUX_HTTP_TIMEOUT_SECONDS = 10         # RSS sentiment, FRED VIX and other optional sources

# Fourth pass F-05: shared request pacing per provider AND credential, across
# every strategy thread in the process. Polygon's limit depends on the
# subscription: 5/min is the free-tier figure this repository was built against
# (see the 20 s per-ticker spacing). VERIFY it for the key in use and override
# with the environment variable; nothing here is a verified subscription limit.
def _positive_rate(name, default):
    """A positive finite requests-per-minute from the environment; the default when unset or invalid."""
    raw = os.getenv(name)
    try:
        val = float(raw) if raw not in (None, "") else default
    except ValueError:
        val = default
    return val if val == val and 0 < val < float("inf") else default


POLYGON_REQUESTS_PER_MINUTE = _positive_rate("SINGHQUANT_POLYGON_REQUESTS_PER_MINUTE", 5)
ALPACA_REQUESTS_PER_MINUTE = _positive_rate("SINGHQUANT_ALPACA_REQUESTS_PER_MINUTE", 150)
RATE_LIMIT_COOLDOWN_SECONDS = 60      # shared pause after a 429 without a usable Retry-After
RATE_LIMIT_COOLDOWN_MAX_SECONDS = 300  # cap for Retry-After and for repeated-429 escalation

# Fourth pass F-07: an order whose outcome cannot be established keeps blocking its
# symbol and keeps its budget reservation (it is never released by age alone);
# it is alerted after this long, and again every MODEL_ALERT_REPEAT_SECONDS.
UNRESOLVED_ORDER_ALERT_SECONDS = 3600

# Fourth pass F-13: a retrained model is only published when every configured
# ticker returned at least this many usable training rows (after features and
# labels). Otherwise the previous verified model stays in place.
MIN_TRAINING_ROWS_PER_TICKER = 200
