#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
SS_RUNTIME="${SS_PYTHON:-python3}"
if [[ -z "${SS_PYTHON:-}" && -x .venv/bin/python ]]; then
    SS_RUNTIME=".venv/bin/python"
fi
SS_COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$SS_COMMAND" in
    test) exec "$SS_RUNTIME" -m unittest discover -s tests -v "$@" ;;
    data|train|evaluate|diagnostics|suite|report|smoke)
        exec "$SS_RUNTIME" -m "state_supervision.${SS_COMMAND}" "$@" ;;
    *) echo 'Usage: bash run.sh {data|train|evaluate|diagnostics|suite|report|smoke|test} [arguments]' ;;
esac
