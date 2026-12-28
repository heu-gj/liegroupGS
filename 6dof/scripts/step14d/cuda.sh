#!/usr/bin/env bash
# Source from a shell in which the permitted GPU is already selected.
step14d_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export PATH="$HOME/conda-envs/py310/bin:$PATH"
export PYTHONPATH="$step14d_root:$step14d_root/scripts"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset step14d_root
