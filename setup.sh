#!/usr/bin/env bash
# LYNCEUS setup for Linux and macOS: virtual environment, pinned packages, datasets, the
# llama.cpp model server and the model file, then the setup check. Options pass through to
# "python -m lynceus setup", for example:  ./setup.sh --no-model
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' \
  || { echo "LYNCEUS needs Python 3.12 or newer (set PYTHON=/path/to/python3.12)"; exit 1; }
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m lynceus setup "$@"
