# P3-A confirmed protocol (2026-12-13, Asia/Taipei)

The user explicitly confirmed all three protocol questions, including the FP32 asynchronous
diagnostic and quality gates for both training fractions. GPU1 must be exclusively idle.
All jobs run serially in detached processes; an external GPU process stops only our worker.

## Grid and timing

LAION 990448x512, Cohere 1000000x768, GIST 1000000x960; K=2000, seed100, exactly20
iterations, no early stopping. Fractions1/.5 share the baseline's CPU randperm and eligible
nonzero initial-center IDs. The .5 subset is the first floor(N/2) rows of that permutation.
All 10 GIST zero vectors remain in the input and have zero cosine contribution; zero vectors
are excluded only from center initialization, as in the existing trainer.

24 main configurations: three datasets x two fractions x four implementations. Three further
FP32 asynchronous controls use fraction1. Each fresh process performs two full warmup builds,
then three independent fresh formal builds. Report median and sample standard deviation
(ddof=1). Start from resident normalized GPU FP32 base; include sampling, initialization,
FP16 conversion, training, final full-base reassignment and GPU CSR. Exclude input upload,
JIT, persistence and correctness checks. No QPS benchmark. TF32 and FP16 reduced-precision
reductions are disabled. Four variants preserve FP32 center accumulation and empty-cluster
or zero-mean center retention.

The asynchronous variants use a fixed-size CUDA histogram instead of dynamically sized
torch.bincount, to avoid its output-size synchronization. FP32 async isolates the combined
host-sync removal/fixed-size-count path from FP16 precision. It is not a benchmark of
removing only a single float(shift) call. v1/v2 retain PyTorch index_add and normalization;
v3 replaces this with GPU sort/CSR + eight-way segmented FP32 partial reduction and fused
normalization/FP16 projection. All variants retain the reference builder's initial setup.

## Separate stage profiling

One additional instrumented build per configuration, after formal trials, records CUDA
events around GEMM, argmax, update, conversion and fused assignment. Do not use this build
for formal median timings. Fused assignment is a single observable interval. Final full
assignment and CSR are separately recorded. The FP32 reference is invoked with an isolated
function-global binding to an instrumented subclass; no source file or module global is changed.

CPU scalar-conversion blocking time is wall-clock `host_sync_wait_s`; it includes waiting
for queued GPU work and is nonadditive with GPU event durations. `host_sync_overhead_s` is
the residual of instrumented wall time minus accounted stages, including initialization,
launch gaps and uninstrumented work: it is an estimate, not an exact synchronization cost.
The breakdown plot uses the separately instrumented builds, clearly labelled as such;
formal speedups and the build comparison use uninstrumented three-trial medians.

## Quality gates

Every formal build checks finite centers, range-valid labels, CSR counts/permutation,
unit-norm centers, 2048 seeded FP64 assignment samples and the full-base assigned cosine
objective recomputed in FP64. Use the same Full FP16 K-tiled scanner, FP32 L2 routing,
and exact archived Top10 GT. LAION/Cohere/GIST use all10K/10K/1K queries and top_c32/96/64.
No STPQ/PQ/RaBitQ encoding in the quality scanner. For each fraction and repeat, v3 must
have absolute objective delta<=1e-3 and absolute recall delta<=0.05 percentage points
versus that fraction's FP32 reference. All observed failures remain visible; no query-driven
retuning or selective deletion. Intermediate variants are checked by the same metrics.

## Memory and archived comparisons

Record Torch peak active/reserved allocation for every build. A separate NVML sampler
requests10ms samples and reports process GPU peak within each formal build call window,
with actual sample count/gap. Sampled peak may miss short spikes; it is not resident index size.
No cache files enter Git. Historical Faiss spherical, cuVS balanced/default and E-means
partition timings are copied with SHA-256, including training sampling/iteration differences.
They are historical workflow comparisons, not equal training-compute or same-day measurements.
Missing entries remain explicitly unavailable. PNG only; no smoothing or invented measurements.
