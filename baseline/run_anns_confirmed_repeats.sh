#!/usr/bin/env bash
# Full graph repeats preserve all first-run settings; no per-point fastest-run selection.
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
  for anns_algo in cagra ggnn; do
    anns_extra=()
    # User explicitly approved this extension after the first T2I scan.
    if [[ "$anns_ds" == T2I && "$anns_algo" == cagra ]]; then
      anns_extra=(--extend-budgets)
    fi
    anns_output="V100/anns_confirmed/$anns_ds/${anns_algo}_repeat.json"
    if [[ -f "$anns_output" ]]; then
      python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="complete"' "$anns_output"
      continue
    fi
    bash baseline/run_anns_confirmed.sh --dataset "$anns_base" --queries "$anns_query" \
      --gt ".cache/anns_confirmed/${anns_ds}_cosine_gt.npz" --algorithm "$anns_algo" \
      --replay-source "V100/anns_confirmed/$anns_ds/${anns_algo}.json" \
      --output "$anns_output" "${anns_extra[@]}"
  done
done
