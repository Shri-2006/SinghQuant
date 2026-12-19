"""
Heartbeat -> display status for the dashboard. Pure functions, no Streamlit
and no broker access, so they can be tested without running the app (which
executes its whole page, broker calls included, on import).
"""
from datetime import datetime, timezone

from core.config import HEARTBEAT_STALE_SECONDS


def status_from_heartbeat(row, now=None, stale_seconds=HEARTBEAT_STALE_SECONDS):
    """row = (last_seen_iso, status) from core.logger.get_heartbeat, or None."""
    if row is None:
        return "DISCONNECTED"
    last_seen_str, status = row
    last_seen = datetime.fromisoformat(last_seen_str).replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    if (now - last_seen).total_seconds() > stale_seconds:
        # A FAULTING strategy deliberately stops refreshing liveness (fourth pass
        # F-02); keep showing why instead of a bare "disconnected".
        return "FAULT" if status == "FAULT" else "DISCONNECTED"
    return status


def heartbeat_indicator(status):
    """A colored label for a heartbeat status."""
    if status == "RUNNING":
        return "🟢 Running Good"
    elif status == "PAUSED":
        return "🟡 Bot Paused"
    elif status == "HALTED":
        return "⛔ Halted (kill switch)"
    elif status == "SUSPECT":
        return "🟠 Suspect data (entries blocked)"
    elif status == "STOPPED":
        return "⚪ Stopped"
    elif status == "DEGRADED":
        return "🟠 Degraded: broker / data / storage unavailable, retrying (entries blocked)"
    elif status == "FAULT":
        return "🔴 Internal fault: cycles failing (watchdog restarts it)"
    else:
        return "🔴 Bot Disconnected"
