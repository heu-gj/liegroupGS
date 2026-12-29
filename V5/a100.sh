#!/usr/bin/env bash
# Use from V5/ in a configured CUDA environment.
set -euo pipefail
: "${ROOT:?Set ROOT to a directory containing data/Replica and outputs/}"
mode="${1:-pilot}"
case "$mode" in
    pilot) flags=(--pilot) ;;
    full) flags=() ;;
    *) echo "usage: bash a100.sh [pilot|full]" >&2; exit 2 ;;
esac
out="${OUT:-runs/${mode}_$(date +%Y%m%d_%H%M%S)}"
python -m unittest -q
if [[ -n "${CHECKPOINT:-}" ]]; then
    python cache.py --root "$ROOT" --checkpoint "$CHECKPOINT" "${flags[@]}"
fi
python run.py --root "$ROOT" --out "$out" "${flags[@]}"
echo "V5.3 results available in $out"
python render.py --root "$ROOT" --run "$out" --controls --steps "${STEPS:-1000}"
