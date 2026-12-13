#!/bin/bash

set -euo pipefail

ROOT="/Users/manareloufigmail.com/Documents/B08_EEM_QuantLab"

PYTHON="/Users/manareloufigmail.com/miniforge3/envs/quantlab_d03/bin/python"

cd "$ROOT"

mkdir -p reports/operations/D08

LOCK="reports/operations/D08/pipeline.lock"

if ! mkdir "$LOCK" 2>/dev/null; then
    echo "Pipeline deja en cours ou verrou residuel"
    exit 1
fi

trap 'rmdir "$LOCK"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== EXECUTION D08 : $(date) ==="

"$PYTHON" src/pipeline_d08.py --refresh

echo "=== FIN EXECUTION D08 ==="
