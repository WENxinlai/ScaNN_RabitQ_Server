# Fresh deployed STPQ v3 quantization comparison

Authorized by the user's fully specified four-method protocol on 2026-12-16.
GPU6 V100 exclusively, detached serial independent dataset/method processes.
Each process: one full discarded warm-up, three fresh builds. No PCA, rotation,
codebook or representation cache is loaded. Fixed K2000 centers/labels and old
random/Top100 pairs are SHA256-verified. TF32 and reduced FP16 reduction are off.

GPU FP32 base/centers/labels are resident before timing. Total includes mapping,
PCA, selector, QR, residual projection, real packed encoding, both biases and CSR
layout; excludes upload/I/O/quality/GT. Synchronized wall-clock phase boundaries.
Encoding = residual projection + quantization + bias construction for v3;
native uses the existing instrumented per-cluster encoding interval. Report this
native boundary limitation explicitly. Other methods reuse unchanged old
algorithms, not old measurements. PQ: 4D, 256 centroids, 100K, seed100, 20 Lloyd.

Actual dimensions are user-frozen LAION 128/128/256 (10/8/7), Cohere
192/192/384 (16/8/4), GIST 160/448/352 (16/8/4). Fresh eigenvalues also run the
unconstrained P2-A selector, timed and recorded as a diagnostic. It does NOT
select these manual/deployed points; no claim of automatic reproduction is made.
Dataset-independent synthetic calibration constants are frozen input constants,
not reused dataset models. No query/GT enters construction or selection.

Beta storage matches the accepted deployed kernels: LAION/Cohere head+delta;
GIST head+total (P1-A's approved precision repair). All use 4B/vector. Pure error
uses FP32 full representation scores with the actual stored bias. Also report
the P0.6b direct-total-beta reference and a deployed-FP16-operand diagnostic;
the latter is not a kernel/QPS measurement. Zero rows always estimate exactly 0.

NVML sampler is external, requested period10ms, restricted to build windows;
timestamp gaps/sample counts disclosed. Peaks include input/context/pools;
Torch active peak excludes native allocations. Actual resident GPU storage is
pointer-deduplicated and excludes input base and quality-only oracle buffers.
All method bars come from this run. Three-repeat mean, sample SD and median;
only PNG, two-decimal annotations (scientific notation for errors).
