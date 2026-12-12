# P1-A: user-confirmed CUDA validation and V100 benchmark

Two confirmed workloads: Cohere 1M/768D, 10K independent queries, H192/M192/F384
at 16/8/4 bits with tc96/R128/local32; GIST 1M/960D, 1K queries, H160/M448/F352
with tc64/R64/local16. Restore the P0.6b native cuVS K2000 partition and P′/codes/
scales/betas with SHA-256, never refit. GIST's ten zero vectors retain their prior rule.
Only two selected representations are restored; no P0.6/P0.6b grid rerun.

Isolated derived WMMA Stage1 adds FP16 beta_head before local selection. Shared-heap
Stage2 decodes uint8 midrise256 and packed low/high-nibble uint4 midrise16, with one
FP32 scale per segment/vector and FP32 query tail. Original proposed mode stores
FP16(beta_total_FP16 - beta_head_FP16), then adds it to the saved head score.
The user approved an explicitly conditional fallback: if this misses the full-query
0.02 pp offline-Recall tolerance, use direct FP16 beta_total/beta_head cancellation
and add the FP32 head-query rounding correction. Index storage stays two FP16 betas.
All three numerical modes are audited; only the requested mode or permitted fallback
is formally timed. Intermediate direct-cancellation-only mode is diagnostic.

The existing heap is retained; its explicit tc limit is extended from1024 to2000
because 2000 lists use32KiB dynamic shared memory and fit V100. R remains<=128.
No existing source or result is modified. JIT artifacts use the ignored P1-A cache.

User confirmed 13 tc budgets:4/8/16/24/32/48/64/96/128/256/512/1024/2000, fixed R/local.
Each forward/reverse point:2 warmups, then3 groups of3 sync wall-clock calls; QPS is
batch divided by the median of the six per-call group means. GPU FP32 query input
to GPU original Top10 IDs includes preprocessing/routing/scanning/reranking/zero
handling. Excludes build/JIT/I/O/initial transfer and all correctness diagnostics.

Three historical baselines (native individual, frozen STPQ v2, K-tiled Full FP16)
are reaggregated from the unchanged raw groups with the same median. They are NOT
contemporaneous interleaved measurements; retain recall variability and all samples.
Fixed recall thresholds are Cohere>=.95 and GIST>=.90, requiring both historical
directions to pass. Also compare exactly matched main tc budgets. No interpolation.

Main-point stage breakdown is separate CUDA events:2 warmups+9 measured calls,
median per stage. The merge_rerank span includes final IDs/zero handling. A second
beta-off pass diagnoses Stage1 marginal time only; it changes candidates and its
rerank output is not a valid quality benchmark. Do not infer pure instruction cost
from this difference or sum stage medians into wall-clock QPS.

GPU execution is background/detached, serial, on a freshly checked idle V100.
Monitor foreign GPU PIDs each second and stop only our worker on interference.
TCR Python/CUDA toolkit, TF32 off, reduced FP16 reduction off, sm70, -O3 --fmad=false.
Small CUDA/packing/heap oracles before full-query correctness, then timed runs.
Index bytes are actual deduplicated CUDA storages, excluding inputs and temporary
workspaces. Correctness and storage gates precede the formal sweep.

Deliver REPORT, raw group records, BENCH_RESULTS, STAGE_BREAKDOWN, AUDIT, and only
PNG strict Pareto scatter. P1-B recommendation requires both datasets' precision/
storage gates and faster threshold QPS than archived native individual; it is not
authorization to start P1-B or a prediction for LAION.
