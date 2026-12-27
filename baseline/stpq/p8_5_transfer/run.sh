#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
[[ $(git branch --show-current) == main ]]
export P85_RUN=${P85_RUN:-run_20261227_01}
[[ "$P85_RUN" =~ ^run_[0-9]{8}_[0-9]+$ ]]
z=/tmp/lwx_p85_${P85_RUN#run_}
o=V100/stpq/p8_5_transfer/$P85_RUN
mkdir -p "$z" "$o"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="$z/ext" MPLCONFIGDIR="$z/mpl" CUPY_CACHE_DIR="$z/cupy"
m=baseline.stpq.p8_5_transfer
st=${1:-all}
shift || true
case "$st" in
  init) [[ -f "$o/PROTOCOL.md" ]] || cp baseline/stpq/p8_5_transfer/PROTOCOL.md "$o/"
        python -m $m.core init ;;
  decide|index) python -m $m.core "$st" ;;
  dev|build|evaluate) python -m $m.launch "$st" "$@" ;;
  all) for i in init dev decide build index evaluate report audit; do bash "$0" "$i"; done ;;
  *) python -m "$m.$st" "$@" ;;
esac
