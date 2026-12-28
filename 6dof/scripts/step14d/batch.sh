#!/usr/bin/env bash
# Launch one family per selected A100. Every single run is a fresh process.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source 6dof/scripts/step14d/cuda.sh
stage="${1:?Use F or J}"
[[ "$stage" == F || "$stage" == J ]]
root=6dof/outputs/step14D_vggt_deeplie_3dgs_v1
results=6dof/results/step14D_vggt_deeplie_3dgs_v1
test -f "$results/smoke_metrics.json"
if [[ "$stage" == J ]]; then test -f "$results/fixed_training.csv"; fi
function launch_family() {
    local family="$1" device="$2" run
    for i in 0 1 2 3; do
        run="$stage-$family$i"
        if [[ -f "$root/$run.json" && -f "$root/$run.pt" ]]; then continue; fi
        CUDA_VISIBLE_DEVICES="$device" python -u -m step14d.train "$run" | tee "$root/$run.log"
    done
}
launch_family A "${A_DEVICE:-0}" & a=$!
launch_family B "${B_DEVICE:-1}" & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
exit "$status"
