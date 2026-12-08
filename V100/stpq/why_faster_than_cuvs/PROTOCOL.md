# Why faster than cuVS: approved E1–E4 protocol, 2026-12-08

User approved all workloads, grids, timing and the no-ncu fallback, and requested
GPU6 serial execution in detached background sessions plus independent Nsight
Systems traces. CPU16–23. Do not edit root production files or cuVS core sources.

## Inputs and fixed representation

Reuse the exact exported centers/labels under the previous experiment's ignored
cache; hash against `fixed_cuvs_partition_ablation/partition/*/RESULT.json` and
validate normalized base/query/exact cosine Top-10 GT hashes. K2000; no clustering.
LAION 990448×512, Cohere 1M×768, GIST 1M×960. Query prefixes come from the same
independent query sets (Cohere held-out test). Frozen head/R/LOCAL_K respectively
256/128/32, 192/128/32, 160/64/16. Base-only residual PCA seed100, 100K sample;
STPQ int8 tail/group32; native bits8/LUT16 and preserved local library. GIST's ten
zeros use the identical prior common mapping/cosine-zero handling. Native rotated
L2 versus original-space FP32 L2 may differ at numerical cluster boundaries.

Display names everywhere in presentation:
- Ours (Cluster-Centric + STPQ)
- STPQ (Unfused Merge + Rerank)
- Cluster-Centric (No Quantization)
- cuVS IVF-RaBitQ (individual)
- cuVS IVF-RaBitQ (fast)

Caption: Cluster-Centric (No Quantization) is FP16 with K-tiling.

## Grids and timing

E1: LAION/Cohere, four methods excluding unfused; batch1/16/64/256/1000/10000,
48 points. Hold budgets chosen from prior batch10000 results: LAION32, Cohere96
for all methods. Do not retune at smaller batches; report their actual Recall.
E2: LAION/Cohere batch10000, GIST batch1000; four methods excluding fast;
13 budgets 4/8/16/24/32/48/64/96/128/256/512/1024/2000, 156 points. Select fastest
measured mean-Recall qualifying point, thresholds .95/.95/.90. Retain directional
Recall min/max and both-direction qualification. Also compare adjacent steps at
matched prior budgets 32/96/64; compare fusion on identical represented inputs.
At tc2000 the fused path uses its existing capacity fallback, explicitly disclosed.
E3: LAION/Cohere batch10000, tc32/96; QT16 vs32, four points. Same prepared index,
R, LOCAL_K, routing, candidate tile16 and K-tile64, and fused Stage2. Isolated
QT16 copy changes only query tile/warp-dependent dimensions. Correctness compares
Top-R and Top10 against QT32 and unfused on batch1/16/17/32/33/65 for all three D.

All 208 complete-QPS points: GPU FP32 query to GPU original Top10 IDs; each
forward/reverse sweep warms twice then measures 3 groups×3 calls with synchronized
wall-clock. QPS=batch/mean seconds over all six group means; never best-of.
Includes rotation/cast, L2 coarse routing, scheduling, scan, merge/rerank and common
ID/zero handling; excludes preparation/JIT/I/O/transfers/GT/diagnostic exports.
One deterministic freshly prepared index per method/dataset; E3 variants share it.
No new preparation-time competition; all E1–E4 timings are newly measured.

E2 selected points and E3: CUDA-event stage diagnostics in independent calls,
2 warmups followed by18 calls, retained per-call stage times. Native event timing
covers its full native search; internal native kernel decomposition comes from
Nsight Systems. Event spans include GPU idle/launch gaps and are not pure kernel
active-time sums. Do not substitute stage sums for complete-QPS wall time.

## E1 sharing and E4 traffic

For actual query-cluster assignments, m_c=queries visiting cluster c, n_c=physical
nonzero cluster size. Cluster sharing=sum(m_c)/count(m_c>0). Effective query tiles
=sum(ceil(m_c/QT)) over nonempty clusters; mean active queries per block is
sum(m_c over nonempty clusters)/effective tiles. Native QT=1. Empty/guard blocks
are separate from productive blocks. Preserve counts and vector-visit totals.

No ncu executable found on host; RmProfilingAdminOnly=0 (permission not denied).
Do not install tools or alter driver settings for this run. L2 hit rate, DRAM
bytes and Tensor Core activity are N/A without hardware counters. Nsight Systems
2024.6.2 CUDA tracing is independent of those counters and is tested first.

E4 profiles Ours and individual on the E2 selected point for all three workloads.
Warm twice outside capture; capture3 complete queries using cudaProfilerStart/Stop
and NVTX labels. Disable CPU sampling/context switches. Keep rep/sqlite in ignored
cache, export kernel names/counts/durations/shares and source hashes to results.
Sum kernel durations is not wall-clock latency; profiler overhead is not removed.
Main kernel grouping is explicit and raw full names are retained for audit.

Model main payload requests (source-level logical loads, not physical transactions):
- Ours Stage1 candidate bytes: 2*head_dim*sum(n_c*ceil(m_c/32)); queries:
  2*head_dim*sum(m_c over nonempty clusters). Counterfactual QT1 candidate bytes:
  2*head_dim*sum(n_c*m_c), same actual routed workload and representation.
- Ours Stage2: count actual valid Top-R entries; tail int8 bytes valid*tail_dim;
  source scale loads valid*(tail_dim/4)*2, distinct scale payload per candidate
  valid*(tail_dim/32)*2; query source requests valid*tail_dim*2. Compiler/cache
  coalescing or elimination can change physical instructions/transactions.
- Native mandatory short code+float3 factor requests: sum(n_c*m_c)*(Dpad/8+12),
  plus per-pair LUT loads pairs*(Dpad/4)*16*2. Each (query,cluster) block loads its
  own LUT. EX_BITS7 extraction reads1 or2 bytes/dimension: count crossings exactly.
  Dynamic threshold determines retained candidates; without changing native core,
  long-code/factor/ID requests are bounded from0 to all visited candidates, and
  full-query loads from0 to all pairs. Do not invent an exact survivor count.
- These scopes exclude coarse routing, metadata, heap, threshold atomics,
  intermediate writes and global merge traffic; they are explicitly scoped main
  payload models, not total application traffic. Compute modeled effective GB/s
  using the corresponding traced scan kernels (Ours head+fused, native scan).
  Values above device DRAM bandwidth do not imply measured bandwidth violations.

E2 first step combines representation and architecture changes: it cannot identify
Tensor Cores alone. QT16 vs32 also changes occupancy/block resource use. Separate
observed time differences from causal hypotheses; nsys time does not prove cache
hit rate or tensor activity.

## Execution and evidence

Detached queue/session with stdin=/dev/null and file logs survives SSH disconnection.
Wait for GPU6 idle before each independent process; monitor every3 seconds and stop
only our own worker process group if a foreign GPU process appears. nsys target
children are identified by ancestry, not confused with interference. Archive any
failed attempt before code changes; retain original timings. Source locks cover
measurement code, native library, original implementation and partition hashes.
PNG only, high-contrast colors, original CSV only, no polished inputs. Any
QPS–Recall frontiers use strict Pareto, no smoothing or synthetic points.
