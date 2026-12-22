# Independent preparation-cost diagnostic

This implements the already-approved independent partition/PCA timing. It does
not alter the selection protocol, frozen partitions, PCA caches, or final index.

The original `Native(export=True)` API performs clustering **and** RaBitQ
encoding. Its inclusive timings remain in `cost/PREPARATION_COST.json`.
The new `baseline/stpq/p5_lite/partition_cost.cu` invokes the same public
cuVS/RAFT operations and stops before any quantization:

- GPU FP32 base; original zero compaction retained.
- Native sampling seed 137, at most 256 training points per cluster.
- K=2000, 20 balanced-k-means iterations, L2Expanded fit and predict.
- Fresh output centers/labels, sampling and final output copies included.
- Independent residual second-moment PCA: 100K base rows, PCG64 seed 100,
  FP64 eigendecomposition, FP32 orthogonal output.
- One complete warmup and five measured repetitions on the corresponding
  dataset's formal timing GPU. No query or GT reads.
- Check finite outputs, label bounds, and 512 sampled nearest-center
  assignments; maximum allowed L2 gap is 1e-4. Checks are outside timing.
- NVML 10 ms sampling; separate Torch allocated peak.

`PURE_PREPARATION_COST.json` contains raw measurements and source/binary hashes.
No generated partition or PCA is persisted or substituted into selection or
query evaluation. The cuVS source tree and old shared library are unchanged.

Report full-build **component sums** separately from paired cached-input
wall-clock measurements. A sum of independent stage medians is not a single
end-to-end build measurement. Calibration-only rejection has no manual-index
build denominator.
