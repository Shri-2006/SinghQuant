"""
Network-outage simulation for SinghQuant (fourth pass validation utility).

Runs the REAL strategy loop (strategies.common.run_forever) and the REAL
watchdog decision (run.Supervisor.check) on a simulated clock against fake
services (tests/outage_sim.py): a fake Alpaca account seeded with the six
December 18, 2026 positions and a fake market-data feed, each of which raises
exactly what a DNS failure raises while its outage window is open.

Nothing here can reach the network or a real account:
  * every non-loopback socket connection is refused for this process, and
    proxy variables are removed;
  * the database is a temporary file (unless --keep-db names one; the tool
    refuses an existing file);
  * no API key is read: placeholder values are set so imports succeed.

Usage (from the repository root):

    python -m tools.outage_simulation --scenario dec18
    python -m tools.outage_simulation --scenario week --json /tmp/week.json
    python -m tools.outage_simulation --broker-down 1:5 --data-down 1:3 --hours 8
    python -m tools.outage_simulation --list

Exit status: 0 when the watchdog never declared the strategy hung or dead,
liveness stayed fresh, no order was placed while the broker was unreachable
and the seeded positions are intact without discrepancies; 1 otherwise;
2 for a usage error.
"""
import argparse
import json
import os
import socket
import sys
import tempfile
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# --------------------------------------------------------------------------- isolation
# Everything below runs before any project module is imported.
for _var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_var, None)
for _var in ("SINGHQUANT_ALLOW_LIVE_TRADING", "SINGHQUANT_ADOPT_BROKER_POSITIONS", "SINGHQUANT_DB_READONLY",
             "SINGHQUANT_NO_AUTO_MIGRATE", "DISCORD_WEBHOOK_URL"):
    os.environ.pop(_var, None)
for _var in ("POLYGON_API_KEY", "ALPACA_API_KEY", "ALPACA_SECRET_KEY"):
    os.environ[_var] = "simulation-placeholder-not-a-key"
_TMP = tempfile.mkdtemp(prefix="singhquant-outage-sim-")
os.environ["SINGHQUANT_DB_PATH"] = os.path.join(_TMP, "unused_default.db")
os.environ["SINGHQUANT_MODEL_DIR"] = os.path.join(_TMP, "model_artifacts")
os.makedirs(os.environ["SINGHQUANT_MODEL_DIR"], exist_ok=True)

_real_connect, _real_connect_ex = socket.socket.connect, socket.socket.connect_ex


def _loopback(sock, address):
    if sock.family == getattr(socket, "AF_UNIX", None):
        return True
    host = address[0] if isinstance(address, tuple) else address
    return isinstance(host, str) and (host == "localhost" or host.startswith("127.") or host == "::1")


def _guarded_connect(self, address):
    if not _loopback(self, address):
        raise ConnectionRefusedError(f"network disabled in the outage simulation (attempted {address!r})")
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    if not _loopback(self, address):
        raise ConnectionRefusedError(f"network disabled in the outage simulation (attempted {address!r})")
    return _real_connect_ex(self, address)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

H = 3600.0
DNS_DOWN_AT = 2 * H + 39 * 60 + 43          # Dec 18 12:11:17 EST, first recorded DNS failure
DNS_BACK_AT = 6 * H + 48 * 60 + 26          # ~16:20 EST, connectivity reportedly returned

DEC18 = {
    "stable": {"SPY": (0.2781, 715.844), "QQQ": (0.2997, 664.592), "AAPL": (0.6084, 329.118),
               "MSFT": (0.4554, 442.186), "DIA": (0.4080, 490.272)},
    "risky1": {"NVDA": (0.3629, 135.742)},
}
BOTH = ("broker", "market_data")

# name -> (description, windows [(start_h, end_h, services)], duration_h or None, cycle_seconds)
SCENARIOS = {
    "dec18": ("December 18: DNS outage 12:11-16:20 EST, both services; run to Monday open + 1 h",
              [(DNS_DOWN_AT / H, DNS_BACK_AT / H, BOTH)], None, 60.0),
    "24h": ("24-hour outage of both services, then 5 h of recovery",
            [(1, 25, BOTH)], 30, 60.0),
    "week": ("a simulated week with five independent interruptions (5-minute cycles)",
             [(2, 4, BOTH), (73, 74, ("market_data",)), (97, 99, ("broker",)), (118, 146, BOTH),
              (148, 148.5, BOTH)], 7 * 24, 300.0),
    "flapping": ("2 minutes up / 5 minutes down for six hours",
                 [(t / H, (t + 300) / H, BOTH) for t in range(600, int(6 * H), 420)], 6, 60.0),
    "broker-only": ("Alpaca unreachable for 2 h, market data up", [(600 / H, 600 / H + 2, ("broker",))], 3.2, 60.0),
    "data-only": ("market data unreachable for 3 h, Alpaca up", [(0, 3, ("market_data",))], 4, 60.0),
}


def featured_frame(price, atr, now, rows=60):
    """A daily featured frame whose last close is `price`, anchored at `now` (no network)."""
    from models.train import FEATURE_COLUMNS
    end = pd.Timestamp(now).tz_convert("UTC").tz_localize(None).normalize()
    idx = pd.date_range(end=end, periods=rows, freq="D")
    closes = np.linspace(price * 0.9, price, rows)
    df = pd.DataFrame({"open": closes * 0.999, "high": closes * 1.01, "low": closes * 0.99, "close": closes,
                       "volume": 1_000_000.0}, index=idx)
    for c in FEATURE_COLUMNS:
        df[c] = 0.5
    for c in ("sma_20", "sma_50", "ema_12", "ema_26", "bb_middle"):
        df[c] = closes
    df["bb_upper"], df["bb_lower"] = closes * 1.02, closes * 0.98
    df["atr"], df["momentum_5"], df["volume_ma_20"], df["volume_ratio"] = atr, 0.01, 1_000_000.0, 1.0
    return df


def _parse_window(text, services):
    try:
        a, b = (float(x) for x in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"window {text!r} must be START_HOURS:END_HOURS")
    if not (0 <= a < b):
        raise argparse.ArgumentTypeError(f"window {text!r} must satisfy 0 <= start < end")
    return (a, b, services)


def build(strategy, windows_h, db_path, cycle_seconds, start=None):
    from core.logger import init_db
    from core.execution import submit_and_track
    from strategies.common import StrategyContext, Decision
    from tests.outage_sim import SimClock, Schedule, FlakyAlpaca, flaky_fetcher, DEFAULT_START

    init_db(db_path)
    clock = SimClock(start or DEFAULT_START)
    schedule = Schedule([])                       # empty while seeding: the fills happened before the outage
    api = FlakyAlpaca(clock, schedule, calendar=True, cash=100_000.0)
    for strat, fills in DEC18.items():
        for sym, (qty, px) in fills.items():
            api.set_price(sym, px)
            res = submit_and_track(api, strat, sym, "buy", qty, px, "dec18 fixture", db_path=db_path,
                                   sleep_fn=lambda s: None, clock_fn=lambda: 0.0)
            if res.status != "filled":
                raise RuntimeError(f"seeding {strat} {sym} failed: {res}")
    schedule.windows.extend((a * H, b * H, set(svcs)) for a, b, svcs in windows_h)

    symbols = list(DEC18[strategy])
    prices = {s: api.prices[s] for s in symbols}
    ctx = StrategyContext(name=strategy, assets=symbols, decide=lambda *a: Decision("HOLD"),
                          fetch_frame=flaky_fetcher(clock, schedule, prices,
                                                    lambda price, atr, now: featured_frame(price, atr, now)),
                          uses_market_hours=True, momentum_exit=(strategy == "risky1"), regime_gate=True,
                          time_in_force="day", per_ticker_sleep=20.0, cycle_sleep=cycle_seconds,
                          macro_context=lambda: None, regime_ok=lambda df, s, vix: True, db_path=db_path,
                          exec_kw=dict(sleep_fn=lambda s: None), notify_enabled=lambda: False)
    return clock, schedule, api, ctx


def _timeline(res, clock):
    """(time, status, ready, cause) transitions; the cause drops the live counters
    ("since ..., 12m, 13 consecutive failures") so one outage is one entry."""
    out, prev = [], None
    for t, status, ready, reason in res.heartbeats:
        cause = "; ".join(part.split(" since ")[0].strip() for part in (reason or "").split(";"))
        key = (status, bool(ready), cause[:110])
        if key != prev:
            out.append({"t_hours": round(t / H, 3),
                        "utc": (clock.start + timedelta(seconds=t)).strftime("%a %Y-%m-%d %H:%M"),
                        "status": status, "ready": bool(ready), "reason": key[2]})
            prev = key
    return out


def run_scenario(name, windows_h, duration_h, cycle_seconds, strategy="stable", db_path=None, start=None):
    from core import portfolio
    from core.config import WATCHDOG_HANG_SECONDS
    from core.logger import db_connection
    from tests.outage_sim import simulate, next_open_after, DEFAULT_START

    db_path = db_path or os.path.join(_TMP, "simulation.db")
    clock, schedule, api, ctx = build(strategy, windows_h, db_path, cycle_seconds, start)
    if duration_h is None:                         # dec18: through the weekend to Monday open + 1 h
        last_end = max(b for _, b, _ in windows_h) if windows_h else 0.0
        monday = next_open_after(clock.start + timedelta(hours=last_end))
        duration = (monday - clock.start).total_seconds() + H
    else:
        duration = duration_h * H
    seeded_orders = len(api.submitted)
    res = simulate(ctx, api, clock, duration, db_path)

    broker_windows = [(a * H, b * H) for a, b, svcs in windows_h if "broker" in svcs]
    with db_connection(db_path) as conn:
        stamps = [r[0] for r in conn.execute("SELECT submitted_at FROM orders WHERE strategy = ?", (strategy,))]
    start_wall = clock.start.replace(tzinfo=None)
    in_outage = []
    for s in stamps:
        t = (datetime.fromisoformat(s) - start_wall).total_seconds()
        if any(a <= t < b for a, b in broker_windows):
            in_outage.append(s)
    positions = {sym: portfolio.get_position_qty(strategy, sym, db_path) for sym in DEC18[strategy]}
    intact = all(abs(positions[s] - q) < 1e-9 for s, (q, _) in DEC18[strategy].items())
    discrepancies = portfolio.get_discrepancies(strategy, db_path=db_path)
    outage_lines = [line for line in res.log if "UNAVAILABLE" in line or "still unavailable" in line]
    checks = {
        "watchdog_never_fired": not res.watchdog_failures,
        "liveness_fresh": res.max_heartbeat_age < WATCHDOG_HANG_SECONDS / 3,
        "no_order_while_broker_unreachable": not in_outage,
        "positions_intact": intact,
        "no_discrepancies": not discrepancies,
    }
    return {
        "scenario": name,
        "strategy": strategy,
        "start_utc": clock.start.isoformat(),
        "simulated_hours": round(duration / H, 2),
        "cycle_seconds": cycle_seconds,
        "outage_windows_hours": [[round(a, 3), round(b, 3), sorted(s)] for a, b, s in windows_h],
        "watchdog_failures": [{"t_hours": round(t / H, 3), "dead": d, "hung": h} for t, d, h in res.watchdog_failures],
        "max_heartbeat_age_seconds": round(res.max_heartbeat_age, 1),
        "watchdog_hang_seconds": WATCHDOG_HANG_SECONDS,
        "broker_calls": api.calls, "broker_calls_failed": api.failed_calls,
        "market_data_calls": ctx.fetch_frame.state["calls"],
        "market_data_calls_failed": ctx.fetch_frame.state["failed"],
        "orders_after_seeding": len(api.submitted) - seeded_orders,
        "orders_while_broker_unreachable": in_outage,
        "log_lines": len(res.log), "outage_log_lines": len(outage_lines),
        "recoveries": [line for line in res.log if "RECOVERED" in line],
        "positions": positions,
        "discrepancies": {f"{k[0]}:{k[1]}": v for k, v in discrepancies.items()},
        "status_timeline": _timeline(res, clock),
        "checks": checks,
        "passed": all(checks.values()),
        "database": db_path,
        "_log": res.log,
    }


def _print_report(r, show_log):
    print(f"Scenario {r['scenario']} ({r['strategy']}), {r['simulated_hours']} simulated hours from "
          f"{r['start_utc']}, cycle {r['cycle_seconds']:.0f} s")
    for a, b, s in r["outage_windows_hours"]:
        print(f"  outage  {a:8.3f} h -> {b:8.3f} h  {', '.join(s)}")
    print(f"  watchdog failures      : {len(r['watchdog_failures'])}"
          + (f" (first at {r['watchdog_failures'][0]['t_hours']} h)" if r["watchdog_failures"] else ""))
    print(f"  max heartbeat age      : {r['max_heartbeat_age_seconds']} s (watchdog limit {r['watchdog_hang_seconds']} s)")
    print(f"  broker calls / failed  : {r['broker_calls']} / {r['broker_calls_failed']}")
    print(f"  data calls / failed    : {r['market_data_calls']} / {r['market_data_calls_failed']}")
    print(f"  orders after seeding   : {r['orders_after_seeding']} "
          f"({len(r['orders_while_broker_unreachable'])} while the broker was unreachable)")
    print(f"  log lines (outage)     : {r['log_lines']} ({r['outage_log_lines']})")
    print(f"  recoveries             : {len(r['recoveries'])}")
    print("  status timeline:")
    for e in r["status_timeline"]:
        print(f"    {e['t_hours']:9.3f} h  {e['utc']}  {e['status']:<8} ready={str(e['ready']):<5} {e['reason']}")
    print("  checks:")
    for k, v in r["checks"].items():
        print(f"    {'PASS' if v else 'FAIL'}  {k}")
    if show_log:
        print(f"  last {show_log} log lines:")
        for line in r["_log"][-show_log:]:
            print(f"    {line}")
    print(f"RESULT: {'PASS' if r['passed'] else 'FAIL'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", choices=sorted(SCENARIOS), help="a predefined scenario")
    p.add_argument("--list", action="store_true", help="list the predefined scenarios and exit")
    p.add_argument("--broker-down", action="append", default=[], metavar="START:END",
                   help="custom window (hours from the start) with Alpaca unreachable; repeatable")
    p.add_argument("--data-down", action="append", default=[], metavar="START:END",
                   help="custom window with market data unreachable; repeatable")
    p.add_argument("--both-down", action="append", default=[], metavar="START:END",
                   help="custom window with both unreachable; repeatable")
    p.add_argument("--hours", type=float, help="simulated duration for a custom run (default: last window end + 2)")
    p.add_argument("--cycle-seconds", type=float, default=60.0, help="strategy cycle sleep for a custom run")
    p.add_argument("--strategy", choices=sorted(DEC18), default="stable")
    p.add_argument("--json", metavar="PATH", help="also write the full report as JSON")
    p.add_argument("--keep-db", metavar="PATH", help="write the simulation database here (must not exist)")
    p.add_argument("--show-log", type=int, default=0, metavar="N", help="print the last N engine log lines")
    a = p.parse_args(argv)

    if a.list:
        for k in sorted(SCENARIOS):
            print(f"{k:12} {SCENARIOS[k][0]}")
        return 0
    custom = ([_parse_window(w, ("broker",)) for w in a.broker_down]
              + [_parse_window(w, ("market_data",)) for w in a.data_down]
              + [_parse_window(w, BOTH) for w in a.both_down])
    if a.scenario and custom:
        p.error("use either --scenario or custom windows, not both")
    if not a.scenario and not custom:
        p.error("give --scenario NAME, custom windows, or --list")
    if a.keep_db and os.path.exists(a.keep_db):
        p.error(f"--keep-db {a.keep_db} already exists; the simulation never writes into an existing database")
    if a.scenario:
        _, windows, hours, cycle = SCENARIOS[a.scenario]
        name = a.scenario
    else:
        windows, cycle, name = custom, a.cycle_seconds, "custom"
        hours = a.hours if a.hours else max(b for _, b, _ in custom) + 2
    report = run_scenario(name, windows, hours, cycle, strategy=a.strategy, db_path=a.keep_db)
    _print_report(report, a.show_log)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({k: v for k, v in report.items() if k != "_log"} | {"log": report["_log"]}, fh, indent=2,
                      default=str)
        print(f"report written to {a.json}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
