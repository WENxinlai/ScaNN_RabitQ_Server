#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-6}"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_reprofile
python - <<'PY'
import json
from pathlib import Path
for ds in ['LAION','SIFT']:
 r=json.loads(Path(f'V100/query_optimization/20261011_reprofile/{ds}.json').read_text())
 assert r['status']=='complete'
PY
metrics=achieved_occupancy,sm_efficiency,dram_read_throughput,dram_write_throughput,dram_read_bytes,l2_tex_read_hit_rate,shared_efficiency,warp_execution_efficiency,stall_sync,stall_exec_dependency,stall_memory_dependency,stall_memory_throttle,stall_pipe_busy,stall_not_selected,tensor_precision_fu_utilization,local_load_transactions,local_store_transactions
for dataset in LAION SIFT; do
 for batch in 1000 10000; do
  stem="$out/${dataset}_b${batch}_counters"
  test ! -e "$stem.csv"
  nvprof --profile-from-start off --kernels kernel_query_tiles --metrics "$metrics" --csv --log-file "$stem.csv" python baseline/profile_query_counters.py --input "/tmp/lwx_query_profile_20261011/${dataset}_b${batch}.pt" --output "$stem.json" > "$stem.log" 2>&1
 done
done
