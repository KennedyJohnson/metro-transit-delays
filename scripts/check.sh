#!/usr/bin/env bash
# Checks; CI runs this on every PR. Uses .venv when present.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -m py_compile model/*.py collector/*.py common/*.py tests/*.py
OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" "$PY" -m pytest -q tests
"$PY" model/validate.py docs/data
for f in docs/*.js tests/parity.js; do node --check "$f"; done
