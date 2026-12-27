#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export P85_RUN=${P85_RUN:-run_20261227_01}
[[ "$P85_RUN" =~ ^run_[0-9]{8}_[0-9]+$ && $(git branch --show-current) == main ]]
n=baseline/stpq/p8_5_transfer
z=/tmp/lwx_p85_${P85_RUN#run_}
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="$z/ext" MPLCONFIGDIR="$z/mpl" CUPY_CACHE_DIR="$z/cupy"
m=baseline.stpq.p8_5_transfer
python -B -c 'from baseline.stpq.p8_5_transfer.core import *
if not path("IO_LOCK").exists():
 seal("IO_LOCK",dict(time=time.time(),decision=sha(path("DECISION_LOCK")),uploaded_rows=4096,code={x:sha(CODE/x) for x in ["stream.py","stream_launch.py","resume.sh","evaluate.py"]}))'
if [[ ${1:-all} == all ]];then
 python -m $m.stream_launch build
 bash $n/run.sh index
 python -m $m.stream_launch evaluate
else
 python -m $m.stream_launch "$@"
fi
