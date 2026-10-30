#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
GPU="${1:?Usage: run_equal_nlist.sh PHYSICAL_GPU_ID}"
PY=/home/lwx/.conda/envs/TCR/bin/python
export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
OUT=/home/lwx/V100/similarity_join_analysis/20261030_equal_nlist_2000
CACHE=/home/lwx/.cache/hitcher_equal_nlist_20261030
mkdir -p "$OUT"
for DATASET in T2I LAION SIFT; do
  if [[ ! -f "$CACHE/$DATASET/DATA.json" ]]; then
    "$PY" -m baseline.hitcher_adapter.prepare_equal_nlist --dataset "$DATASET"
  fi
  "$PY" -m baseline.hitcher_adapter.ours_equal_nlist \
    --dataset "$DATASET" --gpu "$GPU" --cache "$CACHE" --output "$OUT/$DATASET/OURS.json"
  "$PY" -m baseline.hitcher_adapter.suite_equal_nlist \
    --dataset "$DATASET" --gpu "$GPU" --cache "$CACHE" --output "$OUT/$DATASET/Hitcher"
done
"$PY" -m baseline.hitcher_adapter.draw_equal_nlist --results "$OUT"
