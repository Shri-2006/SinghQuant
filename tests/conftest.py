"""
Shared pytest setup.

* Dummy API keys so modules that build clients at import do not crash.
* SINGHQUANT_DB_PATH points the module-level database at a temp file so the
  test-suite never touches the project's real trades.db.
"""
import os
import tempfile

os.environ.setdefault("POLYGON_API_KEY", "test_key")
os.environ.setdefault("ALPACA_API_KEY", "test_key")
os.environ.setdefault("ALPACA_SECRET_KEY", "test_key")
os.environ.pop("SINGHQUANT_ALLOW_LIVE_TRADING", None)
os.environ.pop("SINGHQUANT_ADOPT_BROKER_POSITIONS", None)
_TMP_DB_DIR = tempfile.mkdtemp(prefix="singhquant-tests-")
os.environ["SINGHQUANT_DB_PATH"] = os.path.join(_TMP_DB_DIR, "trades_test.db")
# Phase 2: never touch real model artifacts (the image sets /app/model_artifacts),
# and never inherit the dashboard's read-only or a tool's no-migrate flag.
os.environ["SINGHQUANT_MODEL_DIR"] = os.path.join(_TMP_DB_DIR, "model_artifacts")
os.makedirs(os.environ["SINGHQUANT_MODEL_DIR"], exist_ok=True)
os.environ.pop("SINGHQUANT_DB_READONLY", None)
os.environ.pop("SINGHQUANT_NO_AUTO_MIGRATE", None)

# Fourth pass: the test-suite must never reach a real broker or data provider,
# not even with the dummy keys above. Every outbound connection to a
# non-loopback address is refused (local test servers on 127.0.0.1 still
# work), and proxy variables are dropped so a request cannot leave through a
# local proxy either. Code under test then sees an ordinary network error.
import socket  # noqa: E402

for _var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_var, None)
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


def _loopback(sock, address):
    if sock.family == getattr(socket, "AF_UNIX", None):
        return True
    host = address[0] if isinstance(address, tuple) else address
    return isinstance(host, str) and (host == "localhost" or host.startswith("127.") or host == "::1")


def _guarded_connect(self, address):
    if not _loopback(self, address):
        raise ConnectionRefusedError(f"external network is disabled in tests (attempted {address!r})")
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    if not _loopback(self, address):
        raise ConnectionRefusedError(f"external network is disabled in tests (attempted {address!r})")
    return _real_connect_ex(self, address)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from core.logger import init_db  # noqa: E402
from models.train import FEATURE_COLUMNS  # noqa: E402


@pytest.fixture
def db_path(tmp_path):
    p = str(tmp_path / "trades.db")
    init_db(p)
    return p


def fixture_today():
    """Today's UTC midnight (naive), the anchor for every synthetic bar index."""
    return pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()


def make_featured_df(rows=60, price=500.0, momentum_5=0.01, atr=5.0, end_offset_days=0, nan_last=False, now=None):
    """
    A featured DataFrame with every FEATURE_COLUMNS column; last close == price.

    Bars are daily and END `end_offset_days` before today (UTC), so fixtures
    never age past STALE_BAR_MAX_DAYS as the calendar moves (the original
    hard-coded start="2026-08-01" made the suite fail after 2026-10-04).
    Two frames with different offsets have different bar ids; equal offsets
    give the same bar id. Pass `now` to anchor the bars to a frozen clock.
    """
    if now is None:
        anchor = fixture_today()
    else:
        anchor = pd.Timestamp(now)
        if anchor.tzinfo is not None:
            anchor = anchor.tz_convert("UTC").tz_localize(None)
        anchor = anchor.normalize()
    end = anchor - pd.Timedelta(days=end_offset_days)
    idx = pd.date_range(end=end, periods=rows, freq="D")
    closes = np.linspace(price * 0.9, price, rows)
    df = pd.DataFrame({
        "open": closes * 0.999, "high": closes * 1.01, "low": closes * 0.99, "close": closes,
        "volume": 1_000_000.0,
    }, index=idx)
    for c in FEATURE_COLUMNS:
        df[c] = 0.5
    df["sma_20"] = closes; df["sma_50"] = closes; df["ema_12"] = closes; df["ema_26"] = closes
    df["bb_upper"] = closes * 1.02; df["bb_middle"] = closes; df["bb_lower"] = closes * 0.98
    df["atr"] = atr
    df["momentum_5"] = momentum_5
    df["volume_ma_20"] = 1_000_000.0
    df["volume_ratio"] = 1.0
    if nan_last:
        df.loc[df.index[-1], "rsi"] = np.nan
    return df


class StubModel:
    """Predicts a constant; mimics the sklearn/xgboost surface the engine uses."""
    def __init__(self, prediction=1, n_features=len(FEATURE_COLUMNS)):
        self.prediction = prediction
        self.n_features_in_ = n_features
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        return np.array([self.prediction] * len(X))


class StubHandle:
    def __init__(self, model):
        self.model = model
