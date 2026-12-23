# Reproducing P6-3B/C/D

This experiment uses local, immutable P6 and P6-3A inputs. The TCR environment, original data, native P6 library, profiler and standalone CUDA extension cache are not bundled. Check the paths and SHA-256 values in EXPERIMENT_LOCK.json, P6 BUILD_BINARY.json and P6 PREFLIGHT.json. The observed run used V100-SXM2-32GB, CUDA 12.4, PyTorch 2.6.0+cu124 and Nsight Systems 2024.6.2. Leave the frozen input run IDs unchanged.

For a fresh run on the same machine use a new P63BC run name. Five idle cards are required by this parallel launcher. It reserves one UUID per dataset. If resumed, it waits for those same devices. Each module below is run from the repository root. The original lock was created by freeze on the parent commit. Replication imports that protocol, checks the audited source and snapshots the current tree. The original pilot with division is retained as PILOT_DIVISION.json only in the original run.

```bash
set -euo pipefail
cd /home/lwx
T=/home/lwx/.conda/envs/TCR
export P63BC=run_replication_01
export STPQ_P6_RUN=run_20261222_01 P63_RUN=run_20261223_01
base=.cache/stpq/p6_3bc_fused/$P63BC
src=baseline/stpq/p6_3bc_fused
module=baseline.stpq.p6_3bc_fused
test ! -e "V100/stpq/p6_3bc_fused/$P63BC"
mkdir -p "$base"
"$T/bin/nvcc" -std=c++17 -O3 --fmad=false --prec-div=true --prec-sqrt=true -arch=sm_70 -Xcompiler=-fPIC --shared -Xptxas=-v "$src/encoder.cu" -o "$base/encoder.so" >"$base/compile.log" 2>&1
nvidia-smi
"$T/bin/python" -B -m "$module.replicate"
"$T/bin/python" -B -m "$module.common" pilot DEEP256
"$T/bin/python" -B -m "$module.tune"
"$T/bin/python" -B -m "$module.common" verify
"$T/bin/python" -B -m "$module.pipeline"
"$T/bin/python" -B -m "$module.common" fixtures DEEP256
"$T/bin/python" -B -m "$module.common" ties GIST
"$T/bin/python" -B -m "$module.reduction_order"
"$T/bin/python" -B -m "$module.release"
for task in report figures audit; do
    "$T/bin/python" -B -m "$module.$task"
done
```

For a recovery use the existing run name, verify the binary and locks, and restart only the incomplete phase. The pipeline skips completed phases and checkpoints validated trial records. Read the failure files before attempting recovery. A process still running on a reserved card must finish first. Do not use the archived run for a new measurement.

## Reading the evidence

- WIDTH_LOCK fixes the kernel binary and width decisions. WINNER fixes the implementation before any final timings. In this run choose `build_fixed(inp, "V5G")[-1]` in backend.py for a query-ready frozen-partition index and `"V0"` for rollback. Inputs come from backend.inputs after device configuration. This switch has no effect on the production default.
- SELECTION_RAW and BUILD_RAW contain independent runs. Trial -1 denotes warmup. BUILD_SUMMARY, BUILD_RATIOS and ATTRIBUTION use trials 0–4. D0 compares preallocated V5S and native finalization. The primary query-ready comparison is C.
- QUERY_RAW records all three times for each ordered slot. QUERY_RATIOS compares the winner to V0 and V1, with the same resampled slot indices on both sides. QUALITY includes the additional untimed PT41 reference. PAIRED.npz is keyed by variant, with the original query order. DIFFS and DIFFERENCES compare source-order values after undoing the stable permutation.
- STAGES and MEMORY are separate diagnostic builds. TIMELINE and KERNELS summarize independent Nsight captures in window B. TRACE files contain corresponding API and copy summaries. Large profiler exports remain outside Git.
- REGRESSION_VECTORS contains synthetic input only. Per-segment reference results are in source order. The final biases use the first three segments and are in destination order. fixtures.py checks normal, scatter and gather output, with non-full launch tiles and empty clusters.
- ROW_COUNT_DIAGNOSTIC uses the same 11 rows as input and checks the reference at 11 through 8192 rows. REDUCTION_REPLAY independently reconstructs both reduction trees. NATIVE_TIE_CHECK is a separate untimed diagnostic, excluded from all performance statistics.
