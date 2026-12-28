#!/bin/bash
set -eu
export WORKERS=9
w=6dof/outputs/step14C_latent_lie_pose_optimization_v1
pids=()
for ((i=0;i<WORKERS;i++)); do
 CUDA_VISIBLE_DEVICES=$((i%3)) python -m step14c.fit "$1" "$i" >"$w/$1-$i.log" 2>&1 &
 pids+=($!)
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
((status==0)) && python -m step14c.fit "$1" collect
