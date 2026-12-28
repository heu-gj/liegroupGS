#!/usr/bin/env bash
# Use the local read-only checkouts that own each historical test's artifacts.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source 6dof/scripts/step14d/cuda.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
python -c 'from step14d.collect import sealed; sealed()'
current="$PWD"
work="$PWD/6dof/outputs/step14D_vggt_deeplie_3dgs_v1"
for name in step14a step14as step14b direct14b step14c step14cu step14d; do
    case "$name" in
        direct14b) cd "$current/../LiePoseGS-step14b";;
        step14c|step14cu) cd "$current/../LiePoseGS-$name";;
        *) cd "$current";;
    esac
    export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts"
    python -m unittest discover -v -s "6dof/scripts/$name" -t 6dof/scripts >"$work/test-$name.log" 2>&1 || { tail -25 "$work/test-$name.log"; exit 1; }
    echo "$name"
    tail -4 "$work/test-$name.log"
done
