#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/lwx
export PYTHONPATH="$ROOT:$ROOT/baseline${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=GPU-952b1de7-77f8-dae7-f999-e528d88879b8
export NVIDIA_TF32_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export CUDA_HOME="$ROOT/.conda/envs/TCR" CUDA_PATH="$ROOT/.conda/envs/TCR"
export PATH="$CUDA_HOME/bin:$PATH" TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="$ROOT/.cache/e2e_dedup_v3/extensions"
ds="$1"; method="$2"; shift 2
if [[ "$method" == semhash ]]; then
  export CUDA_VISIBLE_DEVICES=''
  exec "$ROOT/.venvs/semhash_sift_20261111/bin/python" -u -m baseline.e2e_dedup_v3.worker "$ds" "$method" "$@"
elif [[ "$method" == nemo ]]; then
  export PYTHONPATH="$ROOT/.cache/semantic_dedup_incremental/20261111_baseline_integration/nemo_overlay:$PYTHONPATH"
  exec bash "$ROOT/baseline/nemo_adapter/run.sh" -u -m baseline.e2e_dedup_v3.worker "$ds" "$method" "$@"
else
  exec "$ROOT/.conda/envs/TCR/bin/python" -u -m baseline.e2e_dedup_v3.worker "$ds" "$method" "$@"
fi
