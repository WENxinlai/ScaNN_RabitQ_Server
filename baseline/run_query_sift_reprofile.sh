#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_sift_reprofile
mkdir -p "$out"
snap=/tmp/lwx_query_profile_sift_v8_20261011
python baseline/profile_query_sift_v8.py --dataset SIFT --output "$out/SIFT.json" --counter-input-dir "$snap" > "$out/SIFT.log" 2>&1
metrics=achieved_occupancy,sm_efficiency,dram_read_throughput,dram_write_throughput,dram_read_bytes,l2_tex_read_hit_rate,shared_efficiency,warp_execution_efficiency,stall_sync,stall_exec_dependency,stall_memory_dependency,stall_memory_throttle,stall_pipe_busy,stall_not_selected,tensor_precision_fu_utilization,local_load_transactions,local_store_transactions
for name in SIFT_b1000_c20_scan_v8_q32_prefetch SIFT_b1000_c40_scan_v6_q32_alias SIFT_b1000_c40_scan_v8_q32_prefetch SIFT_b1000_c80_scan_v8_q32_prefetch; do
 stem="$out/${name}_counters"
 test ! -e "$stem.csv"
 nvprof --profile-from-start off --kernels kernel_query_tiles --metrics "$metrics" --csv --log-file "$stem.csv" python baseline/profile_query_counters.py --input "$snap/$name.pt" --output "$stem.json" > "$stem.log" 2>&1
done
