"""
Fourth pass: operator-facing behaviour.
  * the watchdog tells an internal fault from a hang from a dead thread (F-02);
  * an order the engine cannot verify is released only by a human, and never
    in a way that drops a fill (F-07, tools/reconcile_order.py);
  * a storage failure while the supervisor starts is a delayed fatal exit;
  * optional services (Discord, SearXNG, RSS sentiment, FRED) stay optional,
    quiet and cheap when unavailable (F-09, F-12).
"""
import itertools
import logging
import threading
from datetime import datetime, timedelta, timezone

import pytest

import run
from core import portfolio
from core.execution import submit_and_track, reconcile_open_orders, has_open_order
from core.logger import log_heartbeat, log_fault_status, db_connection, get_heartbeat_full, get_trades_full
from tests.fakes import FakeAlpaca, FakeAPIError


def _sup(db_path, **kw):
    sent = []
    sup = run.Supervisor({}, db_path=db_path, alert=lambda **a: sent.append(a),
                         clock=itertools.count(0, 1).__next__, **kw)
    return sup, sent


def _age_heartbeat(db_path, strategy, seconds):
    ts = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).replace(tzinfo=None).isoformat()
    with db_connection(db_path) as conn:
        conn.execute("UPDATE heartbeat SET last_seen = ? WHERE strategy = ?", (ts, strategy))


# --------------------------------------------------------------------------- F-02
def test_watchdog_message_distinguishes_fault_hang_and_death(db_path):
    sup, sent = _sup(db_path)
    log_heartbeat("stable", "RUNNING", db_path, ready=True)
    log_fault_status("stable", "internal fault, 4 failed cycle(s) in a row: TypeError: boom", db_path)
    _age_heartbeat(db_path, "stable", 2400)
    log_heartbeat("risky1", "RUNNING", db_path, ready=True)
    _age_heartbeat(db_path, "risky1", 2400)
    assert "INTERNAL FAULT" in sup.describe_failure("stable", [])
    assert "TypeError: boom" in sup.describe_failure("stable", [])
    assert "hung" in sup.describe_failure("risky1", []) and "40 min" in sup.describe_failure("risky1", [])
    assert "died" in sup.describe_failure("risky2", ["risky2"])
    assert "no heartbeat recorded" in sup.describe_failure("risky2", [])


def test_fault_status_never_refreshes_liveness(db_path):
    log_heartbeat("stable", "RUNNING", db_path, ready=True)
    _age_heartbeat(db_path, "stable", 2400)
    before = get_heartbeat_full("stable", db_path)["last_seen"]
    log_fault_status("stable", "boom", db_path)
    hb = get_heartbeat_full("stable", db_path)
    assert hb["last_seen"] == before and hb["status"] == "FAULT" and hb["ready"] is False


def test_supervisor_startup_storage_failure_is_a_delayed_fatal_exit(monkeypatch):
    from core import lifecycle
    import sqlite3
    calls = {}
    monkeypatch.setattr(run, "preflight", lambda: None)
    monkeypatch.setattr(run, "storage_and_schema_preflight", lambda: [])
    monkeypatch.setattr(run, "install_signal_handlers", lambda ev: None)

    class Sched:
        def shutdown(self, wait=False):
            calls["sched"] = True
    monkeypatch.setattr("models.retrain.start_scheduler", lambda: Sched())

    def locked(db_path=None):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(lifecycle, "record_start", locked)

    def fatal(problems, stop_event, alert=None):
        calls["problems"] = problems
        return run.EXIT_FATAL_STARTUP
    monkeypatch.setattr(run, "_fatal", fatal)
    assert run.main() == run.EXIT_FATAL_STARTUP
    assert calls["sched"] and "database is locked" in calls["problems"][0]


# --------------------------------------------------------------------------- F-07 manual release
def _stuck_order(db_path):
    api = FakeAlpaca(cash=100_000, prices={"AAPL": 100.0}, fill_mode="pending")
    res = submit_and_track(api, "stable", "AAPL", "buy", 5.0, 100.0, "x", db_path=db_path,
                           sleep_fn=lambda s: None, clock_fn=itertools.count(0, 100).__next__)
    api.fail_get_order = FakeAPIError("503 service unavailable", 503)
    reconcile_open_orders(api, "stable", db_path)
    row_id = portfolio.open_orders("stable", db_path=db_path)[0]["id"]
    return api, res, row_id


def test_release_tool_dry_run_changes_nothing(db_path, capsys):
    from tools import reconcile_order
    _, _, row_id = _stuck_order(db_path)
    assert reconcile_order.main(["release", str(row_id), "--broker-filled-qty", "0", "--note", "n"],
                                db_path=db_path) == 0
    assert "DRY RUN" in capsys.readouterr().out
    assert len(portfolio.open_orders("stable", db_path=db_path)) == 1


def test_release_tool_refuses_when_the_broker_shows_an_unbooked_fill(db_path, capsys):
    from tools import reconcile_order
    _, _, row_id = _stuck_order(db_path)
    rc = reconcile_order.main(["release", str(row_id), "--broker-filled-qty", "5", "--note", "checked dashboard",
                               "--confirm"], db_path=db_path)
    assert rc == 1 and "REFUSED" in capsys.readouterr().out
    assert len(portfolio.open_orders("stable", db_path=db_path)) == 1


def test_release_tool_releases_a_verified_unfilled_order(db_path, capsys):
    from tools import reconcile_order
    api, _, row_id = _stuck_order(db_path)
    before = portfolio.available_budget("stable", db_path)
    reconcile_order.main([], db_path=db_path)
    assert f"#{row_id}" in capsys.readouterr().out                 # listed with its ids
    rc = reconcile_order.main(["release", str(row_id), "--broker-filled-qty", "0",
                               "--note", "canceled at broker, zero filled", "--confirm"], db_path=db_path)
    assert rc == 0
    assert portfolio.open_orders("stable", db_path=db_path) == []
    assert not has_open_order(api, "stable", "AAPL", db_path)
    assert portfolio.available_budget("stable", db_path) - before == pytest.approx(500.0)   # reservation freed
    last = get_trades_full("stable", db_path)[-1]
    assert last["status"] == "released_manual" and "canceled at broker" in last["reason"]
    assert reconcile_order.main(["release", str(row_id), "--broker-filled-qty", "0", "--note", "again",
                                 "--confirm"], db_path=db_path) == 1           # already terminal


# --------------------------------------------------------------------------- F-09 optional services
def test_unconfigured_discord_skips_the_broker_lookup_entirely(db_path):
    from strategies.common import _safe_notify
    from tests.test_engine import make_ctx
    api = FakeAlpaca(prices={"SPY": 500.0})
    calls = []
    api.get_account = lambda: calls.append(1)
    ctx = make_ctx("stable", api, {"SPY": None}, db_path=db_path)
    ctx.notify_enabled = lambda: False
    ctx.notify = lambda **kw: calls.append(kw)
    _safe_notify(ctx, api, "stable", "t", "x")
    assert calls == []


def test_unconfigured_discord_logs_once(monkeypatch, caplog):
    from data import discord_notifier as dn
    monkeypatch.setattr(dn, "DISCORD_WEBHOOK_URL", "")
    monkeypatch.setattr(dn, "_unconfigured_noticed", False)
    with caplog.at_level(logging.INFO, logger=dn.logger.name):
        for _ in range(20):
            assert dn._post_to_discord({"content": "x"}) is False
    assert len([r for r in caplog.records if "not configured" in r.getMessage()]) == 1
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)
    assert dn.is_configured() is False


def test_failing_discord_is_throttled_and_never_logs_the_webhook(monkeypatch, caplog):
    import requests
    from data import discord_notifier as dn
    from core.resilience import LogThrottle
    secret = "https://discord.example/api/webhooks/123/SECRET-TOKEN"
    monkeypatch.setattr(dn, "DISCORD_WEBHOOK_URL", secret)
    monkeypatch.setattr(dn, "_failure_log", LogThrottle(every=600.0, log=dn.logger.warning))

    def boom(url, **kw):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}")
    monkeypatch.setattr(dn.requests, "post", boom)
    with caplog.at_level(logging.WARNING, logger=dn.logger.name):
        for _ in range(50):
            assert dn._post_to_discord({"content": "x"}) is False
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 1 and "SECRET-TOKEN" not in msgs[0]


def test_searxng_failure_is_not_retried_every_cycle(monkeypatch):
    from data import macro_fetcher as mf
    calls = []
    monkeypatch.setattr(mf, "_search", lambda q: calls.append(q) or "")
    monkeypatch.setattr(mf, "_macro_cache", {"signal": None, "timestamp": 0})
    monkeypatch.setattr(mf, "_search_failed_at", None)
    assert [mf.get_macro_signal() for _ in range(10)] == ["CLEAR"] * 10
    assert len(calls) == 1


# --------------------------------------------------------------------------- F-12 caches
def test_sentiment_failure_is_retried_later_not_pinned_for_the_day(monkeypatch):
    from data import sentiment_fetcher as sf
    t = [0.0]
    monkeypatch.setattr(sf, "_clock", lambda: t[0])
    monkeypatch.setattr(sf, "_sentiment_cache", {})
    monkeypatch.setattr(sf, "_cache_date", {})
    monkeypatch.setattr(sf, "_failed_at", {})
    results = iter([None, 0.4])
    calls = []
    monkeypatch.setattr(sf, "_get_sentiment_from_rss", lambda tk: calls.append(tk) or next(results))
    assert sf.get_sentiment("SPY") == 0.0                # network down: neutral
    assert sf.get_sentiment("SPY") == 0.0 and len(calls) == 1   # not hammered
    t[0] += sf.FAILURE_RETRY_SECONDS + 1
    assert sf.get_sentiment("SPY") == 0.4                # the real value once the feed answers
    assert sf.get_sentiment("SPY") == 0.4 and len(calls) == 2   # then cached for the day


def test_rss_fetch_has_a_timeout(monkeypatch):
    from data import sentiment_fetcher as sf
    seen = {}

    class R:
        content = b"<rss></rss>"

        def raise_for_status(self):
            pass

    def get(url, **kw):
        seen.update(kw)
        return R()
    monkeypatch.setattr(sf.requests, "get", get)
    sf._parse_feed("https://feed.example/rss")
    assert seen.get("timeout") and seen["timeout"] <= 30


def test_vix_cached_on_success_and_failure_backs_off(monkeypatch):
    from models import regime_detector as rd
    t = [0.0]
    monkeypatch.setattr(rd, "_vix_clock", lambda: t[0])
    monkeypatch.setattr(rd, "_vix_cache", {"value": None, "at": None, "failed_at": None})
    answers = iter([18.5, RuntimeError("dns"), 21.0])
    calls = []

    def fetch():
        calls.append(1)
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(rd, "_fetch_vix", fetch)
    assert rd.get_vix() == 18.5
    t[0] += 60
    assert rd.get_vix() == 18.5 and len(calls) == 1       # daily series: reused
    t[0] += rd.VIX_CACHE_SECONDS
    assert rd.get_vix() is None and len(calls) == 2       # expired + failure: unknown, not the old value
    t[0] += 60
    assert rd.get_vix() is None and len(calls) == 2       # failure remembered briefly
    t[0] += rd.VIX_FAILURE_RETRY_SECONDS
    assert rd.get_vix() == 21.0 and len(calls) == 3


@pytest.mark.parametrize("text", ["DATE,VIXCLS\n2026-12-17,nan\n", "DATE,VIXCLS\n2026-12-17,-3\n",
                                  "DATE,VIXCLS\n2026-12-17,.\n"])
def test_vix_rejects_invalid_values(monkeypatch, text):
    from models import regime_detector as rd

    class R:
        def __init__(self, t):
            self.text = t

        def raise_for_status(self):
            pass
    monkeypatch.setattr(rd.requests, "get", lambda url, timeout=None: R(text))
    assert rd._fetch_vix() is None


# --------------------------------------------------------------------------- F-13 retraining integrity
def _frames(tickers, periods=400, seed=1):
    import numpy as np
    import pandas as pd
    idx = pd.date_range("2024-01-01", periods=periods, freq="D")
    rng = np.random.default_rng(seed)
    out = {}
    for t in tickers:
        close = 100 + np.cumsum(rng.normal(size=len(idx)))
        out[t] = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close,
                               "volume": rng.integers(1e5, 2e5, len(idx)).astype(float)}, index=idx)
    return out


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    d = tmp_path / "models"
    d.mkdir()
    monkeypatch.setenv("SINGHQUANT_MODEL_DIR", str(d))
    return str(d)


def test_incomplete_training_data_publishes_nothing_and_keeps_the_model(model_dir, monkeypatch, capsys):
    import data.polygon_fetcher as pf
    from models import train, artifacts
    from core.config import STABLE_ASSETS
    monkeypatch.setattr(pf, "get_multiple_tickers", lambda tickers, s, e, delay=12, **kw: _frames(tickers))
    train.train_and_save("stable", "2024-01-01", "2024-12-31", delay=0)
    first = artifacts.load_manifest()["artifacts"]["stable_model.pkl"]["file"]
    # next retrain: one ticker missing (rate-limited / outage), another too short
    monkeypatch.setattr(pf, "get_multiple_tickers",
                        lambda tickers, s, e, delay=12, **kw: {**_frames(tickers[2:], seed=2),
                                                               **_frames(tickers[1:2], periods=60, seed=3)})
    assert train.train_and_save("stable", "2024-01-01", "2024-12-31", delay=0) is None
    out = capsys.readouterr().out
    assert "INCOMPLETE" in out and f"{STABLE_ASSETS[0]}: no data" in out and "usable rows" in out
    assert artifacts.load_manifest()["artifacts"]["stable_model.pkl"]["file"] == first


def test_training_completeness_rules():
    from models.train import training_completeness
    assert training_completeness(["A", "B"], {"A": 300, "B": 250}, min_rows=200) == []
    assert training_completeness(["A", "B"], {"A": 300}, min_rows=200) == ["B: no data"]
    assert "only 50" in training_completeness(["A"], {"A": 50}, min_rows=200)[0]


def test_accuracy_none_does_not_raise_after_publish(model_dir, monkeypatch):
    import data.polygon_fetcher as pf
    from models import train
    monkeypatch.setattr(pf, "get_multiple_tickers", lambda tickers, s, e, delay=12, **kw: _frames(tickers))
    model, acc = train.train_and_save("stable", "2024-01-01", "2024-12-31", test_size=0.0, delay=0)
    assert model is not None and acc is None


def test_one_strategy_failing_does_not_stop_the_other_retrain(monkeypatch):
    import models.train as train
    from models import retrain
    done = []

    def fake(strategy, start, end, **kw):
        if strategy == "stable":
            raise RuntimeError("polygon 503")
        done.append(strategy)
        return object(), 0.5
    monkeypatch.setattr(train, "train_and_save", fake)
    assert retrain.retrain_all() == {"stable": False, "risky1": True}
    assert done == ["risky1"]


def test_historical_fetch_skips_a_failing_ticker_and_stops_on_shutdown(monkeypatch):
    import pandas as pd
    import data.polygon_fetcher as pf
    from core import ratelimit
    calls = []

    def hist(t, s, e, timespan="day", api_key=None):
        calls.append(t)
        if t == "B":
            raise RuntimeError("429 exceeded the maximum requests")
        return pd.DataFrame({"close": [1.0]}, index=[pd.Timestamp("2024-01-01")])
    monkeypatch.setattr(pf, "get_historical_data", hist)
    stop = threading.Event()
    ratelimit.set_shutdown_event(stop)
    try:
        assert set(pf.get_multiple_tickers(["A", "B", "C"], "s", "e", delay=0)) == {"A", "C"}
        stop.set()
        calls.clear()
        assert set(pf.get_multiple_tickers(["A", "B", "C"], "s", "e", delay=60)) == {"A"}
        assert calls == ["A"]                              # the 60 s delay ended at once
    finally:
        ratelimit.set_shutdown_event(None)


# --------------------------------------------------------------------------- P2: health, dashboard, deploy
def _hb(db_path, strategy, status, age, ready=False, reason="x"):
    log_heartbeat(strategy, status, db_path, ready=ready, degraded_reason=reason)
    _age_heartbeat(db_path, strategy, age)


def test_healthcheck_degraded_is_alive_and_fault_goes_unhealthy_when_stale(db_path):
    from tools import healthcheck
    _hb(db_path, "stable", "DEGRADED", 30, reason="broker outage (network) since ...")
    _hb(db_path, "risky1", "RUNNING", 5, ready=True)
    state = healthcheck.collect(db_path)
    assert state["strategies"]["stable"]["alive"] is True and state["strategies"]["stable"]["degraded"] is True
    assert healthcheck.main(["liveness"], db_path=db_path) == 0        # an outage is not a dead container
    assert healthcheck.main(["readiness"], db_path=db_path) == 1
    _hb(db_path, "stable", "RUNNING", 5)
    log_fault_status("stable", "internal fault: TypeError", db_path)
    _age_heartbeat(db_path, "stable", 1200)
    state = healthcheck.collect(db_path)
    assert state["strategies"]["stable"]["fault"] is True and state["strategies"]["stable"]["alive"] is False
    assert healthcheck.main(["liveness"], db_path=db_path) == 1


def test_dashboard_shows_degraded_and_fault_instead_of_disconnected(db_path):
    # dashboard/status.py, not the Streamlit app: importing the app runs its page,
    # broker calls included, which a test must never do.
    from core.logger import get_heartbeat
    from dashboard.status import status_from_heartbeat, heartbeat_indicator
    _hb(db_path, "stable", "DEGRADED", 30)
    assert status_from_heartbeat(get_heartbeat("stable", db_path)) == "DEGRADED"
    assert "Degraded" in heartbeat_indicator("DEGRADED")
    _hb(db_path, "stable", "RUNNING", 5)
    log_fault_status("stable", "boom", db_path)
    _age_heartbeat(db_path, "stable", 1200)
    assert status_from_heartbeat(get_heartbeat("stable", db_path)) == "FAULT"
    assert "Internal fault" in heartbeat_indicator("FAULT")
    _hb(db_path, "risky1", "RUNNING", 1200)
    assert status_from_heartbeat(get_heartbeat("risky1", db_path)) == "DISCONNECTED"
    assert status_from_heartbeat(None) == "DISCONNECTED"


def test_setup_script_bootstraps_pip_only_inside_a_venv():
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    setup = open(os.path.join(root, "setup.sh")).read()
    boot = setup.index("python -m ensurepip")
    upgrade = setup.index("python -m pip install --upgrade pip")
    assert boot < upgrade                                     # bootstrap happens before the first pip use
    assert "does not modify the system Python" in setup
    assert "uv pip install --python" in setup                 # fallback when ensurepip is unavailable
    # --pinned without --with-rl leaves out the RL-only pins; with it, torch comes from the CPU index first
    assert "grep -viE '^[[:space:]]*(torch|stable-baselines3|gymnasium)" in setup
    assert 'pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu' in setup


def test_secret_env_files_never_reach_the_image_or_git():
    import os
    import fnmatch
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in (".dockerignore", ".gitignore"):
        patterns = [l.strip() for l in open(os.path.join(root, name)) if l.strip() and not l.startswith("#")]
        for f in (".env", ".env.local", ".env.production", "prod.env", ".env.backup"):
            assert any(fnmatch.fnmatch(f, p) for p in patterns if not p.startswith("!")), (name, f)
