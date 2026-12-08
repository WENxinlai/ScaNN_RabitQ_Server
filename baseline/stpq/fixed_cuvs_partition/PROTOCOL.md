# Fixed native cuVS partition — approved 2026-12-08

User explicitly approved all items before implementation: 13 budgets, 8-bit/LUT16,
L2 routing, common GIST zero handling, three independent preparations, deduplicated
memory accounting, and an isolated read-only native partition export interface.

## Workload and representation

|Dataset|Base|D|Query batches|STPQ head/R/local|Threshold|
|---|---:|---:|---|---|---|
|LAION image→image|990448|512|1000/10000|256/128/32|.95|
|Cohere Wikipedia|1000000|768|1000/10000|192/128/32|.95|
|GIST|1000000|960|1000|160/64/16|.90|

Use existing normalized FP32 inputs and exact cosine Top-10 GT under
`.cache/e2e_final/stage2_{local,text}/input/`; validate original array hashes.
Cohere uses the independently held-out test split. Do not use query/test to
reselect representation parameters. Refit base-only uncentered residual PCA
on a seed100 sample of 100K base vectors for each fresh STPQ preparation.
Tail is signed 8-bit, group32, FP16 scales; head/query are FP16 with FP32 accumulation.

Native cuVS balanced L2 fit/predict: K2000, 20 iterations,
max_train_points_per_cluster256, sampling seed137 (native), rotation seed7 (native).
Build on all logical base rows once per dataset, capture the exact original FP32
centers and uint32 labels. Verify labels against actual native cluster membership.
Persist only partition/PCA-sized metadata in the ignored cache, not duplicate datasets.
Original centers are never normalized, reconstructed by inverse rotation, or recomputed.

Four methods: Ours; Full FP16 (No Quantization, K-tiled); cuVS IVF-RaBitQ
(individual); cuVS IVF-RaBitQ (fast). Both native versions use bits_per_dim8/LUT16.
All downstream preparations receive identical centers/labels; native constructors
use construct_on_gpu without clustering. Required short-code transposition is the
existing native load_transposed layout convention and belongs to preparation.

GIST's ten zeros participate in original partitioning. All four adapters then
retain their original IDs as a cosine-zero side list, encode the same nonzero rows
with unchanged labels, and merge zero scores on GPU. Zero queries return IDs0..9.
The common ID/zero treatment and allocations are inside timed queries/preparation.

## Query grid and timing

Shared top_c/nprobe: 4,8,16,24,32,48,64,96,128,256,512,1024,2000.
There are 260 aggregated points, 520 directional points and 4680 timed calls.
Ours tc<=1024 uses fused merge/rerank; tc2000 uses the existing equivalent unfused
fallback with all costs included. Full FP16 uses the same K-tiled implementation
on all three dimensions. No root production code changes.

GPU6 initially selected, CPU16–23. All jobs are independent processes, serial on
one V100. Check idleness before every job and sample foreign GPU processes every
3 seconds. If another user occupies this GPU, terminate only our own worker,
invalidate that job, and stop the queue. A monitor cannot exclude sub-sample overlap.

GPU-resident normalized FP32 query → GPU original Top-10 IDs. Each forward/reverse
budget sweep: 2 warmup calls, then 3 groups of 3 calls, perf_counter with CUDA sync.
Average all six per-call group means; QPS = batch / mean time. Include query
conversion/rotation, L2 routing, scheduling, scanning, merge/rerank, zero handling,
output allocation. Exclude I/O, initial host/device transfers, GT, JIT and static
preparation. Query only the first formal prepared index, without selecting the best
of three builds. Every raw time is retained, not the minimum.

Recall aggregates the two directional observations by their mean, matching stage2;
retain min/max and flag whether both directions meet each threshold. A strict
deterministic-recall assertion initially stopped LAION individual after all query
timings. Untimed checks reproduced small fluctuations with the unmodified native
library; recovery preserves that RAW.csv byte-for-byte and only completes the two
missing fresh preparations. Historical source lock and failure evidence remain in
attempts/strict_recall_assertion. No search/kernel/timing/grid change was made.

Ours/FP16 choose clusters by 2q·c−||c||²; STPQ center score remains q·c.
Native search is unmodified and computes rotated FP32 L2 routing. Outside timing,
compare native cluster sets against the unrotated L2 reference for every query and
budget. Report all boundary differences, assert maximum boundary-score discrepancy
<1e-4; do not claim bitwise identical candidate sets where differences occur.
This tolerance diagnoses FP32 arithmetic, not permission to change the partition.

## Preparation and memory

One warmup and three independent fresh preparations per method/dataset (36 formal).
Input FP32 base and fixed partition are already GPU resident. Total preparation
includes zero filtering/mapping, metadata, PCA/rotation, quantization, layout and
static query setup; excludes partitioning, I/O, transfer, JIT and audit/export.
Record each repetition and mean/sample SD. Split PCA, encoding and layout where
available. Encoding stage includes residual rotation and generation of FP16 head,
int8 tail/scales (Ours), or native per-cluster rotation and RaBitQ encoding. Native
rotation-matrix construction and scaling initialization remain in total preparation.
FP16 encoding is N/A; conversion/reorder time is counted, never presented as free.

Report pointer-deduplicated required resident index allocation payloads (codes or
FP16 vectors, scales/factors, IDs, centers, rotation/PCA, offsets, maps and zero IDs).
Native retained quantization workspaces are separately inventoried by pointer/size;
also report total retained bytes. Exclude input base/query, freed temporary buffers,
allocator reservations and CUDA context from index bytes. These are not NVML peaks.
Read-only inventory methods exist only in the isolated source snapshot.

## Integrity and output

Compilation uses cuvs_bench_env NVCC12.4 and existing local cuVS VERSION26.06.00
archive (with prior modifications). Python distribution cuvs26.4.0 is not the
implementation version. Isolated copies add capture, diagnostic route copying and
measurement/inventory only. Original tree/archive and root production code stay intact.
Store source/binary hashes, the minimal isolated patch, exact partition hashes,
input hashes, correctness results and GPU monitor samples.

Output: V100/stpq/fixed_cuvs_partition_ablation/{REPORT.md,QPS_RECALL.png,
TARGET_QPS.csv,RAW per run,POINTS.csv,PARETO_POINTS.csv,PREPARATION_TRIALS.csv,
PREPARATION_MEMORY.csv,ROUTING_AUDIT.csv,SOURCES.json}.
Use common Okabe-Ito styles and explicit method names. Axes recall@10/QPS;
caption: “Fixed identical cuVS partition; Quantization–Kernel Co-Design comparison”.
Strict Pareto from original RAW.csv, straight segments, no smoothing/interpolation
or polished inputs. Preserve historical plots. Choose fastest measured point meeting
each recall threshold, report actual recalls and Ours/method QPS ratios; these are
threshold comparisons, not exactly equal-recall estimates.

Run: `python -m baseline.stpq.fixed_cuvs_partition.queue --gpu 6` in TCR.
Compile separately: `python -m baseline.stpq.fixed_cuvs_partition.compile`.
Only reuse successful results with the same source lock; failures require inspection.
