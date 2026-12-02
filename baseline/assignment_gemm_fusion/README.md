# FP32 matrix product + anisotropic loss epilogue

Next isolated implementation after assignment_layout_v2. Production remains
unchanged. The user approved fixed-input operator ablation on 2026-12-02;
see PROTOCOL.md.

## Implementation

`ops.cu:gemm_loss<FUSED>` uses a64×64 output tile, depth8,256threads. Every
thread owns a4×4 output fragment (16 FP32 accumulators). Each depth step loads
sample and center slices into padded shared arrays; threads reuse those values
while doing explicit FP32 FMA. Tail rows, centers and dimensions are masked.
No FP16/TF32 conversion or Tensor Core instructions are requested.

- `FUSED=false`: output FP32 dot products; original2D kernel computes loss.
- `FUSED=true`: directly apply the same explicitly rounded FP32 loss expression
  to dot accumulators and scatter into changed columns of the existing cache.
- Argmin remains separate. Unchanged cache columns are preserved.
- Center selection/norms, dynamic allocation, and full-cache argmin are included
  in the operator timing. Full trajectory reconstruction and cache restore are
  excluded. Round1 uses a persistent cache and sentinel old centers to force all
  columns changed uniformly across paths; it is not a fresh-cache build timer.

The SIMT implementation is a first fixed configuration, not a claim that it is
competitive with cuBLAS. The independent custom-GEMM path makes this measurable:
separate vs fused isolates epilogue fusion under identical dot accumulation;
cuBLAS vs separate measures the cost of replacing the vendor GEMM.

## Numerical gate

Same FP32 type does not imply same reduction order as cuBLAS. Full1M×2000
cache and final argmin are compared on rounds1/21/50/100 of **one unchanged
reference trajectory**. Candidate outputs never update that trajectory.
Separate/fused custom paths must be bitwise identical. Also check FP64 error on
1024 seed100 rows and all changed centers, preserving actual4096-row cuBLAS
shapes when obtaining sampled dot products. FP64 loss reference uses the same
stored FP32 norms and eta cast to double, isolating evaluation error from the
norm/weight preparation. Errors include both changed and retained entries in
full-cache comparisons. A SHA digest of the entire candidate cache verifies
separate/fused agreement without keeping another8GB copy.

Reference and old-cache snapshots occupy16GB extra for this diagnostic. Report
that overhead separately from the working cache and dynamic peak; do not label
the diagnostic's total allocation as production index memory. Hashing, FP64
checks and profiling are outside all formal operator trials.

## Related implementation guidance

[Flash-KMeans](https://arxiv.org/html/2603.09229v1) motivates fusion of distance
calculation and selection; its H200 results are not V100 predictions.
Local cuVS fused_distance_nn epilogues demonstrate distance transformations on
GEMM accumulators. This first implementation tests loss/cache-store fusion,
keeps full caching and torch.min, and uses custom FP32 SIMT without copying
third-party source. A later CUTLASS variant may improve GEMM throughput if this
experiment shows vendor-GEMM replacement is the limiting cost.

Run in TCR: `python -m baseline.assignment_gemm_fusion.run smoke`, then detached
`python -m baseline.assignment_gemm_fusion.run queue --gpu 5`.

## Measured outcome (2026-12-02)

All120 fixed-input trials completed. Fusion versus the identical separate
custom-GEMM path is1.18–1.32× faster; versus cuBLAS it is slower in rounds1/21
and faster in rounds50/100. See the result directory's INTERPRETATION.md.
The full-cache bitwise gate failed at iteration100: labels agree, but92,075
loss entries differ. Untimed localization identifies the last576-row cuBLAS
sliced-GEMM tail; all244 full4096-row blocks agree. The conditional formal
runner is present with a pre-launch numerical guard; no full-partition trial
was executed. `localize.py` is correctness-only. Production remains unchanged.
