#!/usr/bin/env bash
set -euo pipefail
if (($# != 3)); then
    echo "Usage: run_scene.sh SCENE GPU PYTHON" >&2
    exit 2
fi
scene=$1
export CUDA_VISIBLE_DEVICES=$2
python=$3
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$(dirname "$0")"
for level in N10 N05 N20; do
    for seed in 401 502 603; do
        "$python" campaign13b.py --phase formal --scene "$scene" --seed "$seed" --levels "$level"
    done
done
