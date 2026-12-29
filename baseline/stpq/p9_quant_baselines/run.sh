#!/bin/bash
set -euo pipefail
cd /home/lwx
test "$(git branch --show-current)" = main
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH=$CUDA_HOME/bin:$PATH PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2
export T=/tmp/lwx_p9_20261228_01
export TORCH_EXTENSIONS_DIR=$T/ext MPLCONFIGDIR=$T/mpl CUPY_CACHE_DIR=$T/cupy
export PYTHONPATH=/home/lwx:$T/python:$T
export LD_LIBRARY_PATH=$T/deps/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
a=baseline/stpq/p9_quant_baselines
case $1 in
 gpu|score|export)
 export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "${P9_DEVICE:-7}" --query-gpu=uuid --format=csv,noheader)
 python -u "$a/gpu.py" "$@" ;;
 cpu) export OPENBLAS_NUM_THREADS=24 OMP_NUM_THREADS=24 MKL_NUM_THREADS=24
 shift; numactl --physcpubind=0-23 --preferred=0 python -u "$a/cpu.py" "$@" ;;
 *) python -u "$a/$1.py" "${@:2}" ;;
esac
