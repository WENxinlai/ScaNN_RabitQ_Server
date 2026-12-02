# Cached assignment: data layout and warp reduction

This isolated candidate preserves the FP32 expression, GEMM shapes, full N×K
loss cache, exact changed-center criterion and first-ID tie rule. Production
`CachedBuilder` remains unchanged. See PROTOCOL.md for approved evaluation.

`fused.py:LayoutBuilder.assign` selects three experiments:

1. **store2d**: CUDA grid.y is sample row; grid.x tiles changed centers. Threads
   read adjacent dot products and scatter updated losses. Eliminates per-element
   64-bit division/remainder used to recover row/column from a flat index.
   Original `torch.min` still scans the full cache.
2. **warp**: one warp per sample, four warps per128-thread block. Each lane
   processes centers lane+32*t, then warp shuffles combine minima and NaN flags.
   Updated losses also feed the minimum; unchanged losses come from the cache.
   No cross-warp barrier or shared reduction arrays.
3. **hybrid**: use warp when all centers changed; otherwise store2d. This
   condition is fixed before evaluation; no timing-based threshold tuning.

This tests two specific implementation hypotheses: cheaper index arithmetic /
regular row-level work and less synchronization. Runtime improvement is measured,
not assumed. Fusion can lose to separate kernels on sparse changed columns.

## Related mechanisms and next direction

[Flash-KMeans (2026)](https://arxiv.org/html/2603.09229v1) fuses distances with
online argmin and uses sort-inverse updates. Its H200 evaluation motivates
reducing intermediate traffic; performance does not transfer directly to V100.
The present experiment keeps the cache and cuBLAS GEMM to preserve exact numeric
behavior. It is not an implementation of FlashAssign.

Local cuVS source has fused distance/reduction epilogues in
`cuvs_rabitq/cpp/src/distance/detail/fused_distance_nn/` and
`cuvs_rabitq/cpp/src/distance/detail/fused_distance_nn.cuh`.
A later GEMM+anisotropic-loss epilogue could avoid writing/reading dot products,
but needs SM70 support and independent numeric validation: changing the dot
product accumulation order can change boundary assignments. No such replacement
or lower precision is included in this round.

[CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
specifically discusses integer division/modulo overhead (12.1.4), warp-aligned
control flow (12.1.2), and block synchronization costs (12.1.3). These motivate
removing row-index division and block-wide reduction barriers. The 2D path also
changes launch geometry, so runtime differences do not isolate division alone.
This round does not measure DRAM hardware counters and cannot prove bandwidth
saturation from elapsed time alone.
