#!/usr/bin/env bash
# One process per selected A100. Every run starts with a fresh model and Adam state.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/step14d/cuda.sh
mode="${1:?choose F or J}"
[[ "$mode" == F || "$mode" == J ]]
work=outputs/step14E2
function fit_subset() {
  local gpu="$1"
  shift
  CUDA_VISIBLE_DEVICES="$gpu" python -u -m step14e2.fit "$@" | tee "$work/$mode-$gpu.log"
}
fit_subset "${DEVICE_A:-1}" S0-"$mode" S2-"$mode" S4-"$mode" & first=$!
fit_subset "${DEVICE_B:-0}" S1-"$mode" S3-"$mode" S5-"$mode" & second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
if [[ "$status" != 0 ]]; then exit 1; fi
python -m step14e2.collect "$mode"
