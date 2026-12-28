#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
phase=${1:?smoke or pilot}
[[ "$phase" == smoke || "$phase" == pilot ]]
workers=${WORKERS:-8}
mkdir -p 6dof/outputs/step14B_direct_vggt_deeplie_v1
pids=()
for ((i=0;i<workers;i++)); do
 CUDA_VISIBLE_DEVICES=$((i%2)) python -m direct14b.run worker "$phase" "$i" "$workers" >"6dof/outputs/step14B_direct_vggt_deeplie_v1/$phase-$i.log" 2>&1 &
 pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status==0)) && python -m direct14b.run collect "$phase"
