#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_layout_reprofile
snap=/tmp/lwx_query_profile_layout_20261011
python baseline/profile_query_layout.py --dataset LAION --output "$out/LAION.json" --counter-input-dir "$snap" > "$out/LAION.log" 2>&1
metrics=achieved_occupancy,sm_efficiency,dram_read_throughput,dram_write_throughput,dram_read_bytes,l2_tex_read_hit_rate,shared_efficiency,warp_execution_efficiency,stall_sync,stall_exec_dependency,stall_memory_dependency,stall_memory_throttle,stall_pipe_busy,stall_not_selected,tensor_precision_fu_utilization,local_load_transactions,local_store_transactions
for name in LAION_b10000_c180_scan_v6_q32_alias LAION_b1000_c176_scan_v3_q32_d128_both LAION_b1000_c43_scan_v3_q32_d128_both LAION_b1000_c43_scan_v6_q32_alias; do
 stem="$out/${name}_counters"
 test ! -e "$stem.csv"
 nvprof --profile-from-start off --kernels kernel_query_tiles --metrics "$metrics" --csv --log-file "$stem.csv" python baseline/profile_query_counters.py --input "$snap/$name.pt" --output "$stem.json" > "$stem.log" 2>&1
done
