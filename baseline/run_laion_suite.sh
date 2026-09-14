#!/usr/bin/env bash
# Launch only the confirmed LAION workload. An interrupted run is never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
laion_run="${1:?Provide a new run name}"
[[ "$laion_run" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
laion_root="V100/anns_confirmed/LAION/$laion_run"
laion_cache="${2:-.cache/anns_confirmed/LAION/$laion_run}"
mkdir -p "$laion_root"
set -C
exec >"$laion_root/suite.log" 2>&1
set +C
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
trap 'laion_code=$?; printf "Suite exited at %s with code %s\n" "$(date -Is)" "$laion_code"' EXIT
nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv
for laion_method in cagra ggnn ours; do
  if [[ -e "$laion_root/smoke_$laion_method.json" ]]; then
    python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"]=="complete" and r["mode"]=="smoke"' "$laion_root/smoke_$laion_method.json"
  else
    bash baseline/run_laion.sh --mode smoke --algorithm "$laion_method" --cache "$laion_cache" --output "$laion_root/smoke_$laion_method.json"
  fi
done
if [[ -f "$laion_cache/gt.npz" ]]; then
  printf 'Reusing preserved GT cache %s; every method verifies normalized-data and GT hashes.\n' "$laion_cache"
else
  bash baseline/run_laion.sh --mode prepare --cache "$laion_cache" --output "$laion_root/prepare.json"
fi
for laion_method in cagra ggnn ours; do
  bash baseline/run_laion.sh --mode benchmark --algorithm "$laion_method" --cache "$laion_cache" --output "$laion_root/$laion_method.json"
done
printf 'All three LAION runs completed. Validation and explicit whole-run selection remain.\n'
