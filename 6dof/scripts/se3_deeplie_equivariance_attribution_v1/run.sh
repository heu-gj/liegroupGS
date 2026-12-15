#!/usr/bin/env bash
set -euo pipefail
BASE=/shares2/zhangqun/LiePoseGS/6dof
NS=se3_deeplie_equivariance_attribution_v1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$BASE:$BASE/scripts:$BASE/scripts/$NS"
export XDG_CACHE_HOME="$BASE/outputs/$NS/environment/cache" MPLCONFIGDIR="$BASE/outputs/$NS/environment/matplotlib" TORCH_HOME="$BASE/outputs/$NS/environment/torch"
exec /shares2/zhangqun/conda-envs/py310/bin/python -B "$BASE/scripts/$NS/$1" "${@:2}"
