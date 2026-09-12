#!/usr/bin/env bash
# Run after the cuVS/Ours suite; uses its exact GT caches.
set -euo pipefail
cd "$(dirname "$0")/.."
ggnn_sizes=("$@")
if [[ $# == 0 ]]; then ggnn_sizes=(100000 1000000); fi
for ggnn_n in "${ggnn_sizes[@]}"; do
  for ggnn_dataset in SIFT T2I; do
    if [[ "$ggnn_dataset" == SIFT ]]; then ggnn_base=SIFT/sift_base.fbin; else ggnn_base=Text2Image/base.1M.fbin; fi
    ggnn_output="V100/similarity_join/${ggnn_dataset}_${ggnn_n}_cosine_k10/ggnn.json"
    if [[ -f "$ggnn_output" ]]; then
      python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="complete", "Incomplete output: choose a new path"' "$ggnn_output"
      continue
    fi
    bash baseline/run_ggnn_join.sh --dataset "$ggnn_base" --limit "$ggnn_n" \
      --gt ".cache/similarity_join/${ggnn_dataset}_${ggnn_n}_k10_gt.npz" \
      --output "$ggnn_output"
  done
done
