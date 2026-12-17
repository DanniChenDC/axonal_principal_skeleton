#!/usr/bin/env sh
# Run the complete principal-skeleton workflow (scripts 01-10).
#
# The shell wrapper only selects an interpreter; all orchestration, logging,
# example/demo-data handling, and retrieval live in scripts/run_all.py.
#
# Examples:
#   scripts/run_all.sh
#   scripts/run_all.sh --demo --skip-baselines
#   PYTHON=/path/to/envs/axonal-principal-skeleton/bin/python scripts/run_all.sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

if [ -n "${PYTHON:-}" ]; then
    PY="$PYTHON"
elif command -v python3 >/dev/null 2>&1; then
    PY=python3
elif command -v python >/dev/null 2>&1; then
    PY=python
else
    echo "ERROR: no python3/python interpreter found; set PYTHON=/path/to/python" >&2
    exit 127
fi

exec "$PY" "$SCRIPT_DIR/run_all.py" "$@"
