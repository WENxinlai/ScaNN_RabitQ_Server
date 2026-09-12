#!/usr/bin/env bash
# User-approved independent-query protocol; sequential, single GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
for anns_ds in SIFT T2I; do
  if [[ "$anns_ds" == SIFT ]]; then
    anns_base=SIFT/sift_base.fvecs
    anns_query=SIFT/sift_query.fvecs
  else
    anns_base=Text2Image/base.1M.fbin
    anns_query=Text2Image/query.public.100K.fbin
  fi
  anns_gt=".cache/anns_confirmed/${anns_ds}_cosine_gt.npz"
  if [[ ! -f "$anns_gt" ]]; then
    bash baseline/run_anns_confirmed.sh --dataset "$anns_base" --queries "$anns_query" --gt "$anns_gt" --prepare-only
  fi
  for anns_algo in cagra ggnn ours; do
    anns_output="V100/anns_confirmed/$anns_ds/${anns_algo}.json"
    if [[ -f "$anns_output" ]]; then
      python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="complete", "Incomplete output; inspect before resuming"' "$anns_output"
      continue
    fi
    bash baseline/run_anns_confirmed.sh --dataset "$anns_base" --queries "$anns_query" --gt "$anns_gt" --algorithm "$anns_algo" --output "$anns_output"
  done
done
