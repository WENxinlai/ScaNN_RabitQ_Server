#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
out=${1:?provide a new results directory}
mkdir -p "$out"
# Cooperative lock prevents this suite's methods sharing the measured GPU.
exec 9>/home/lwx/.cache/semantic_dedup/gpu1.lock
flock -n 9
export CUDA_VISIBLE_DEVICES=1
for dataset in LAION T2I SIFT; do
  for method in nemo ours; do
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv > "$out/${dataset}_${method}_before.csv"
    baseline/nemo_adapter/run.sh baseline/nemo_adapter/benchmark.py --dataset "$dataset" --method "$method" --output "$out/${dataset}_${method}.json" > "$out/${dataset}_${method}.log" 2>&1
  done
done
/home/lwx/.conda/envs/TCR/bin/python draw/draw_cross_dataset_dedup.py "$out" > "$out/summary.log"
