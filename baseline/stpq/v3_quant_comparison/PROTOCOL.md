# STPQ v3 quantization comparison — proposed protocol

Status: quantization benchmark awaiting the explicit confirmation requested in
this conversation. Plot-only work is authorized and complete; no GPU job has
been started for this experiment.

Datasets: LAION 990448x512, Cohere 1Mx768, GIST 1Mx960. Reuse the archived native
cuVS K2000 partition; verify input/partition/pair hashes. Fixed deployed P1
configurations (not the new offline allocator choices):
- LAION 128D10b + 128D8b + 256D7b, FP16 beta_head/beta_delta.
- Cohere 192D FP16 + 192D8b + 384D4b, FP16 beta_head/beta_delta.
- GIST 160D FP16 + 448D8b + 352D4b, FP16 beta_head/beta_total.
Comparator: cuVS IVF-RaBitQ individual, 8-bit, existing isolated construct_on_gpu.

Proposed runtime: GPU6 exclusive, detached serial independent method processes;
1 full warmup and 3 fresh formal builds per method/dataset (18 formal builds).
No learned PCA/rotation/code cache restoration inside a fresh build. Start with
GPU FP32 base + fixed centers/labels; total includes zero mapping, base-only
100K seed100 FP64 PCA, per-segment QR rotation, 41-rho [.55,1] cosine-optimal
midrise + FP32 LS encoding, beta computation and index layout. Exclude clustering,
input uploads, JIT, quality checks and file I/O. Report mean/sample SD of total
and encoding separately. Declare exact per-method encoding boundaries; native
instrumented interval and STPQ encoder substeps must not be silently equated.
TF32 and reduced FP16 accumulation disabled.

Resident index: actual required storages deduplicated by pointer; native retained
workspaces separate. NVML process-build peak and PyTorch active peak are extra
columns, not the resident-memory metric. Preserve GIST zero-vector handling.

Error: reuse 100K random query/base pairs and every test query x exact Top100
neighbor pairs, including original hashes. Full representation IP estimate from
final stored codes/scales/beta with FP32 query, FP64 SSE. Supplement with deployed
CUDA scoring-rounding formula; distinguish that diagnostic from pure encoding
error. No new pair sampling or GT construction.

Figures: QUANTIZATION_TIME.png, QUANTIZATION_MEMORY.png, QUANTIZATION_ERROR.png,
QPS_RECALL.png; consistent high-contrast methods, two-decimal annotations (RMSE
scientific notation), 3-repeat sample SD where measured. Main quantization bars
include only STPQ v3 and native individual. Raw trials/error blocks and audit
remain available.

QPS: reuse P1-A/P1-B raw-backed observed Pareto curves, no new QPS timing. Keep
P2-A interleaved main points separate, never splice them into old curves. Existing
P1A_RECALL_QPS.png / P1B_LAION_RECALL_QPS.png updated with connecting segments at
the user's request; originals preserved under archived_figures. Baseline curves
retain historical measurement labels. Connecting lines guide the eye, no
synthetic measurements/smoothing. Existing experiment sources and raw files are
unchanged. Only the two explicitly requested historical PNGs are replaced.
