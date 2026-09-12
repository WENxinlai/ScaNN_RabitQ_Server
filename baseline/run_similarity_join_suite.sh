#!/usr/bin/env bash
# Sequential single-GPU pilot. Existing completed outputs are preserved.
set -euo pipefail
cd "$(dirname "$0")/.."
join_sizes=("${@:-100000 1000000}")
if [[ $# == 0 ]]; then join_sizes=(100000 1000000); fi
run_join() {
  bash baseline/run_similarity_join.sh "$@"
}
completed() {
  if [[ ! -f "$1" ]]; then return 1; fi
  if ! python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] == "complete"' "$1"; then
    printf 'Incomplete result exists; inspect it and choose a new output path: %s\n' "$1" >&2
    exit 2
  fi
}
for join_n in "${join_sizes[@]}"; do
  for join_dataset in SIFT T2I; do
    if [[ "$join_dataset" == SIFT ]]; then join_base=SIFT/sift_base.fbin; else join_base=Text2Image/base.1M.fbin; fi
    join_gt=".cache/similarity_join/${join_dataset}_${join_n}_k10_gt.npz"
    join_dir="V100/similarity_join/${join_dataset}_${join_n}_cosine_k10"
    join_clusters=2000
    if [[ "$join_n" -le 100000 ]]; then join_clusters=512; fi
    if [[ ! -f "$join_gt" ]]; then
      run_join --dataset "$join_base" --limit "$join_n" --gt "$join_gt" --prepare-only --eval-queries 2048
    fi
    join_common=(--dataset "$join_base" --limit "$join_n" --gt "$join_gt" --batch-sizes 1000 10000 --repeats 3 --clusters "$join_clusters")
    for join_algo in cagra nn_descent ivf_flat ours; do
      join_output="$join_dir/${join_algo}.json"
      if completed "$join_output"; then continue; fi
      join_grid=(32 64 128 256)
      if [[ "$join_algo" == ours || "$join_algo" == ivf_flat ]]; then join_grid=(8 16 32 64 128); fi
      run_join "${join_common[@]}" --algorithm "$join_algo" --search-grid "${join_grid[@]}" --output "$join_output"
    done
    for join_algo in cagra nn_descent; do
      join_output="$join_dir/${join_algo}_degree64.json"
      if completed "$join_output"; then continue; fi
      run_join "${join_common[@]}" --algorithm "$join_algo" --graph-degree 64 --intermediate-degree 128 --output "$join_output"
    done
    if [[ "$join_n" -le 100000 ]] && ! completed "$join_dir/brute_force.json"; then
      run_join "${join_common[@]}" --algorithm brute_force --output "$join_dir/brute_force.json"
    fi
  done
done
