#!/bin/bash
set -eu
export WORKERS=6
w=6dof/outputs/step14CU_optimized_direct_refinement_v1
[[ "$1" == smoke || "$1" == pilot ]]
nvidia-smi --query-gpu=index,uuid,timestamp,memory.used,memory.free,utilization.gpu --format=csv >"$w/$1-gpus.csv"
pids=()
for ((i=0;i<WORKERS;i++)); do
 CUDA_VISIBLE_DEVICES=$((i%2)) python -m step14cu.fit "$1" "$i" >"$w/$1-$i.log" 2>&1 &
 pids+=($!)
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
((status==0)) && python -m step14cu.fit "$1" collect
