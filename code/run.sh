#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python="${SS_PYTHON:-python3}"
if [[ -z "${SS_PYTHON:-}" && -x .venv/bin/python ]]; then
    python=".venv/bin/python"
fi
if [[ $# == 0 || $1 == help ]]; then
    set -- --help
fi
exec "$python" run.py "$@"

