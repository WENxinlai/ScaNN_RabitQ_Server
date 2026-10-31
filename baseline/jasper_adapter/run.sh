#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export PATH="/home/lwx/.conda/envs/TCR/bin:$PATH"
export PYTHONPATH="/home/lwx/.cache/jasper_20261030/python_deps:/home/lwx/.cache/jasper_20261030/source/python:/home/lwx${PYTHONPATH:+:$PYTHONPATH}"
jasper_cuda_env=/home/lwx/.conda/envs/cuvs_env
jasper_math_root="$jasper_cuda_env/lib/python3.10/site-packages/nvidia"
export LD_LIBRARY_PATH="$jasper_math_root/cublas/lib:$jasper_math_root/curand/lib:$jasper_math_root/cusolver/lib:$jasper_math_root/cusparse/lib:$jasper_math_root/nvjitlink/lib:$jasper_cuda_env/targets/x86_64-linux/lib:/home/lwx/.conda/envs/TCR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${JASPER_GPU:-0}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
exec /home/lwx/.conda/envs/TCR/bin/python -u -m baseline.jasper_adapter.runner --gpu "$CUDA_VISIBLE_DEVICES" "$@"
