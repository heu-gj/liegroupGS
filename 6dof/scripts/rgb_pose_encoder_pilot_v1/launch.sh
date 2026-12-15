#!/usr/bin/env bash
set -euo pipefail
ROOT=/shares2/zhangqun/LiePoseGS/6dof
OUT="$ROOT/outputs/rgb_pose_encoder_pilot_v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT:$ROOT/scripts:$ROOT/scripts/rgb_pose_encoder_pilot_v1"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_EXTENSIONS_DIR="$OUT/environment/torch_extensions" XDG_CACHE_HOME="$OUT/environment/cache"
export PYTHONPYCACHEPREFIX="$OUT/environment/pycache" CUDA_CACHE_PATH="$OUT/environment/cuda_cache"
export MPLCONFIGDIR="$OUT/environment/matplotlib" CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=/usr/local/cuda-12.2 PATH="/shares2/zhangqun/conda-envs/py310/bin:/usr/local/cuda-12.2/bin:$PATH"
export MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.9
mkdir -p "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME/torch/kernels"
if [ ! -d "$TORCH_EXTENSIONS_DIR/gsplat_cuda" ]; then
 cp -a "$ROOT/outputs/replica_6dof_baseline_v1b/environment/torch_extensions/gsplat_cuda" "$TORCH_EXTENSIONS_DIR/"
fi
exec /shares2/zhangqun/conda-envs/py310/bin/python -B "$ROOT/scripts/rgb_pose_encoder_pilot_v1/$1" "${@:2}"
