#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/step14d/cuda.sh
phase="${1:?smoke pilot oof mix full}"
shift
if [[ "$phase" == oof || "$phase" == mix ]]; then
  python -m step14e2c.pilot_review --check
fi
read -r -a devices <<<"${GPUS:-0 1}"
pids=()
for slot in "${!devices[@]}"; do
  dev="${devices[$slot]}"
  CUDA_VISIBLE_DEVICES="$dev" python -u -m step14e2c.train "$phase" "shard-$slot-${#devices[@]}" "$@" >"outputs/step14E2C/$phase-${1:-all}-$slot.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
