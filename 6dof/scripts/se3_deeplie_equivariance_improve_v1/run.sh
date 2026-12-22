#!/usr/bin/env bash
set -euo pipefail
BASE=/data1/users/zhangqun/projects/LiePoseGS/6dof
NS=se3_deeplie_equivariance_improve_v1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$BASE:$BASE/scripts:$BASE/scripts/$NS"
export XDG_CACHE_HOME="$BASE/outputs/$NS/environment/cache" MPLCONFIGDIR="$BASE/outputs/$NS/environment/matplotlib" TORCH_HOME="$BASE/outputs/$NS/environment/torch"
export CUDA_VISIBLE_DEVICES="${IMPROVE_GPU_UUID:-}"
exec /data1/users/zhangqun/conda-envs/py310/bin/python -B "$BASE/scripts/$NS/$1" "${@:2}"
