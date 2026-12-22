#!/usr/bin/env bash
set -euo pipefail
BASE=/data1/users/zhangqun/projects/LiePoseGS
NS=replica_6dof_continuation_audit_v1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$BASE/6dof:$BASE/6dof/scripts:$BASE/6dof/scripts/$NS"
export MPLCONFIGDIR="$BASE/6dof/outputs/$NS/environment/matplotlib" XDG_CACHE_HOME="$BASE/6dof/outputs/$NS/environment/cache"
exec /data1/users/zhangqun/conda-envs/py310/bin/python -B "$BASE/6dof/scripts/$NS/$1" "${@:2}"
