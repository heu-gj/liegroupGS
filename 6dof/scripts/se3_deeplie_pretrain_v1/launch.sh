#!/usr/bin/env bash
set -euo pipefail
ROOT=/data1/users/zhangqun/projects/LiePoseGS/6dof
OUT="$ROOT/outputs/se3_deeplie_pretrain_v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT:$ROOT/scripts:$ROOT/scripts/se3_deeplie_pretrain_v1"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export XDG_CACHE_HOME="$OUT/environment/cache" PYTHONPYCACHEPREFIX="$OUT/environment/pycache"
export CUDA_CACHE_PATH="$OUT/environment/cuda_cache" MPLCONFIGDIR="$OUT/environment/matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$XDG_CACHE_HOME"
exec /data1/users/zhangqun/conda-envs/py310/bin/python -B "$ROOT/scripts/se3_deeplie_pretrain_v1/$1" "${@:2}"
