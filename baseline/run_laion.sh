#!/usr/bin/env bash
# Exactly one logged LAION process; deliberately does not invoke old dataset suites.
set -euo pipefail
cd "$(dirname "$0")/.."
laion_env=/home/lwx/.conda/envs/TCR
laion_output=''
for ((laion_i=1;laion_i<=$#;laion_i++)); do
  laion_j=$((laion_i+1))
  if [[ "${!laion_i}" == --algorithm && "${!laion_j}" == cagra ]]; then laion_env=/home/lwx/.conda/envs/cuvs_env; fi
  if [[ "${!laion_i}" == --output ]]; then laion_output="${!laion_j}"; fi
done
[[ -n "$laion_output" ]] || { echo 'Require --output'; exit 2; }
mkdir -p "$(dirname "$laion_output")"
[[ ! -e "$laion_output" && ! -e "$laion_output.log" ]] || { echo 'Refusing to overwrite output/log'; exit 2; }
# noclobber protects the log reservation from concurrent launches.
set -C
exec >"$laion_output.log" 2>&1
set +C
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export LD_LIBRARY_PATH="$laion_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$laion_env/bin:$PATH" CUDA_HOME="$laion_env"
export PYTHONPATH="/home/lwx/.cache/similarity_join/ggnn-python${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_CUDA_ARCH_LIST=7.0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4 GLOG_minloglevel=1
printf 'LAION start: %s\n' "$(date -Is)"
exec "$laion_env/bin/python" -u baseline/benchmark_laion.py "$@"
