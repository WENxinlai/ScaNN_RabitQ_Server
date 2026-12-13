# P3-B approved protocol

User explicitly approved all three follow-up questions. GPU1 UUID is pinned in
run.sh. Independent detached processes run serially and only on an idle V100;
foreign compute work stops our process group, never the other user.

- LAION 990448x512, COHERE 1Mx768, GIST 1Mx960; K2000, seed100, exactly20 iterations;
  frac1/.5; four b0-b3 methods; 2 complete warmups + 3 fresh formal builds each.
- GPU FP32 base to centers, full labels, CSR. Sample/initialization/casts/workspace
  allocations/training/final assignment included; input upload/JIT/quality excluded.
- Median and sample SD. One separate instrumented build per configuration.
- b0 retains P3-A v1 arithmetic; b1 replaces update with eight-way sorted reduction;
  b2 reuses a score buffer and directly writes float4 warp argmax outputs;
  b3 uses two buffers with producer-ready and consumer-done dependency events.
- LAION b2 frac1 preflight: B4096/8192, 2warm+3formal. Minimum median wins, ties4096.
  Read base only; no query/GT; lock one batch for all methods/datasets. Changing B
  changes b0's historical comparison scope; P3-A remains B4096.
- Same input hashes and initial IDs as P3-A. Every formal build checks finite data,
  unit centers, CSR, 2048 FP64 assignment checks and whole-base FP64 cosine mean.
  Objective absolute difference <=1e-3 relative to archived same-frac/same-trial
  PyTorch FP32. Recall uses frozen Full FP16 K-tiled scanner, FP32 L2 routing,
  complete10K/10K/1K queries, exact Top10 GT and top_c32/96/64. Signed recall delta
  and .05pp reference marker retained, no deletion. Archived FP32 async exists
  only frac1; frac.5 unavailable, not silently filled or rerun.
- Instrumented CUDA events report GEMM sum, argmax sum and joint assignment span.
  Overlapping sums must not be stacked; b3 argmax_or_overlap_s is the joint span.
  Formal runs have only non-timing dependency events. Independent nsys capture
  checks actual GPU-kernel overlap and launch counts, not QPS/performance input.
- No editing old implementations/results. Caches and traces stay under ignored
  .cache/spherical_cuda_p3b. Commit task-only sources/results and observed memory.

## Explicit resource migration approval

After LAION frac1 b0-b3 completed, another user occupied GPU1. The queue waited
before launching the next job. User approved moving the remaining20 configurations
to idle GPU6. Keep every(dataset,frac) four-method comparison on one GPU. Original
GPU1 results remain intact. dispatch.py sets GPU visibility before torch import;
measured ops/api/trainer/worker/common/run.sh source lock is unchanged. GPU UUID
is in every worker provenance and summary row. Preflight and overlap trace remain
GPU1 evidence; no claim that their measured overlap percentage is a GPU6 result.
