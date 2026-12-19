#!/bin/bash
# SinghQuant dependency install.
#
# Usage:
#   bash setup.sh                       # core paper-trading runtime + pytest (CPU-only, no torch)
#   bash setup.sh --with-rl             # + risky2 PPO: torch from the CPU wheel index, SB3, gymnasium
#   bash setup.sh --with-backtest       # + vectorbt
#   bash setup.sh --with-dashboard      # + streamlit
#   bash setup.sh --with-optional       # + google-genai macro fallback
#   bash setup.sh --all                 # everything above
#   bash setup.sh --pinned [--all]      # original exact pins (Python 3.11 only)
#
# Notes
# * alpaca-trade-api 3.0.0 pins websockets<11 and aiohttp==3.8.2, which conflict
#   with polygon-api-client and do not build on Python 3.12+. It is installed
#   WITHOUT its declared dependencies and the packages it actually imports are
#   installed loosely afterwards (same recipe as CI).
# * torch is always taken from https://download.pytorch.org/whl/cpu so a Linux
#   install never downloads the CUDA/NVIDIA wheels (several GB). Without
#   --with-rl, --pinned leaves out the RL-only pins (torch, stable-baselines3,
#   gymnasium): nothing outside risky2 imports them.
# * A virtual environment made by `uv venv` has no pip. setup.sh installs pip
#   INTO that venv (ensurepip, or uv if ensurepip is unavailable). It never
#   bootstraps pip into a system Python: create and activate a venv first.
set -euo pipefail

PINNED=0; RL=0; BT=0; DASH=0; OPT=0
for arg in "$@"; do
  case "$arg" in
    --pinned) PINNED=1 ;;
    --with-rl) RL=1 ;;
    --with-backtest) BT=1 ;;
    --with-dashboard) DASH=1 ;;
    --with-optional) OPT=1 ;;
    --all) RL=1; BT=1; DASH=1; OPT=1 ;;
    *) echo "unknown option: $arg"; exit 2 ;;
  esac
done

# --- pip bootstrap (fourth pass F-15) -----------------------------------------
in_venv() {
  python -c 'import sys; sys.exit(0 if sys.prefix != getattr(sys, "base_prefix", sys.prefix) else 1)'
}
if ! python -m pip --version >/dev/null 2>&1; then
  if in_venv; then
    echo "pip is not installed in this virtual environment (uv venv creates none); installing it into the venv"
    if ! python -m ensurepip --upgrade; then
      if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$(command -v python)" pip
      else
        echo "ERROR: cannot install pip into this venv (no ensurepip, no uv). Recreate it with 'uv venv --seed'." >&2
        exit 1
      fi
    fi
  else
    echo "ERROR: 'python -m pip' is unavailable and this is not a virtual environment." >&2
    echo "       Create and activate one first (python3 -m venv .venv, or uv venv --seed)." >&2
    echo "       setup.sh does not modify the system Python." >&2
    exit 1
  fi
fi

python -m pip install --upgrade pip

if [[ "$PINNED" == "1" ]]; then
  # The pinned file lists every component; torch is pre-installed from the CPU
  # index so the pin resolves to the +cpu build instead of the CUDA one.
  if [[ "$RL" == "1" ]]; then
    python -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-py311-pinned.txt
  else
    pinned_no_rl="$(mktemp)"
    # also drop the CPU torch index: without torch it is not needed, and a non-RL
    # install then does not depend on download.pytorch.org being reachable
    grep -viE '^[[:space:]]*(torch|stable-baselines3|gymnasium)[[:space:]]*==|^[[:space:]]*--extra-index-url[[:space:]]+https://download\.pytorch\.org' \
      requirements-py311-pinned.txt > "$pinned_no_rl"
    python -m pip install -r "$pinned_no_rl"
    rm -f "$pinned_no_rl"
  fi
else
  python -m pip install -r requirements-core.txt -r requirements-dev.txt
  [[ "$RL" == "1" ]]   && python -m pip install -r requirements-rl.txt
  [[ "$BT" == "1" ]]   && python -m pip install -r requirements-backtest.txt
  [[ "$DASH" == "1" ]] && python -m pip install -r requirements-dashboard.txt
  [[ "$OPT" == "1" ]]  && python -m pip install -r requirements-optional.txt
fi

python -m pip install "alpaca-trade-api==3.0.0" --no-deps
if [[ "$PINNED" == "1" ]]; then
  # exact, verified versions (amd64 and arm64) for reproducible images
  python -m pip install -r requirements-alpaca-runtime.txt
else
  python -m pip install msgpack websocket-client PyYAML deprecation aiohttp "websockets>=10"
fi

echo "Dependencies installed (pinned=$PINNED rl=$RL backtest=$BT dashboard=$DASH optional=$OPT)."
echo "Next: create .env (see README), then run: python -m pytest tests/ -q"
