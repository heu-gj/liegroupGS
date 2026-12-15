#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT"
export TORCH_EXTENSIONS_DIR="$ROOT/environment/torch_extensions"
export XDG_CACHE_HOME="$ROOT/environment/cache"
mkdir -p "$ROOT/environment/cache/torch/kernels"
export PYTHONPYCACHEPREFIX="$ROOT/environment/pycache"
export CUDA_CACHE_PATH="$ROOT/environment/cuda_cache"
export MPLCONFIGDIR="$ROOT/environment/matplotlib"
export CUDA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_HOME=/usr/local/cuda-12.2
export PATH="/shares2/zhangqun/conda-envs/py310/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.9
exec /shares2/zhangqun/conda-envs/py310/bin/python -B "$ROOT/scripts/$1" "${@:2}"
