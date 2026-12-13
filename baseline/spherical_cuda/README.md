# P3-A isolated CUDA spherical partition implementation

This directory is independent of production, partition_opt and existing STPQ kernels.
The user confirmed all three protocol questions on 2026-12-13; see PROTOCOL.md.
Formal result status is recorded in V100/spherical_cuda_p3a/QUEUE_STATUS.json.

Implemented primitives (sm_70 compilation and correctness tests passed):

- `gemm`: cuBLAS half inputs with float accumulation/output, for the unfused variant.
- `assign`: 32 samples per CTA, 128-center tiles, 64-dimensional shared-memory tiles;
  eight warps execute WMMA and reduce argmax on chip. Writes only N labels and N values.
  Partial sample/center/dimension tiles are zero padded; exact ties prefer smaller IDs.
- `counts`: fixed-size GPU histogram, avoiding dynamic output sizing.
- `update`: GPU sorting/CSR, eight disjoint row segments per cluster, FP32 partial sums,
  then fused mean, normalization, empty/zero-sum preservation and FP16 center projection.

`test_ops.py` tests odd sizes, tile edges, ties, empty and zero-sum clusters, normalization,
CSR counts and non-default CUDA stream execution. It performs no performance benchmark.

Confirmed measurement grid: three datasets, fractions 1 and .5, four main variants,
two complete warmups and three fresh formal builds each. An additional FP32 asynchronous
diagnostic at fraction 1 separates removal of host synchronization from precision changes.

The baseline remains the existing `SphericalBuilder` arithmetic, with exactly 20 iterations.
CUDA events cannot directly measure CPU synchronization overhead. Host blocking durations
include GPU waiting and must not be added to GPU execution time. Fused assignment has a
single timing column; it cannot be truthfully split into independently measured GEMM/argmax.

Protocol approval and correctness tests are required by the queue before measurement.
Only an otherwise idle V100 may be used for timing. Cached large artifacts belong under
`.cache/spherical_cuda_p3a/`, never Git. Results belong under `V100/spherical_cuda_p3a/`.
