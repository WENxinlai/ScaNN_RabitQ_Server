# CPU-style centroid aggregation on GPU: controlled ablation

User approved this exact workload on 2026-11-27. This experiment only computes
cluster sums, counts and arithmetic means for **fixed labels**. It does not run
assignment, anisotropic matrix construction/solve, RaBitQ, or queries, and it does
not modify production code.

## Motivation and source audit

Google ScaNN's current `SinglePassUnbalancedFloat32PartitionAssignmentAndAggregate`
in [gmm_utils.cc](https://github.com/google-research/google-research/blob/master/scann/scann/utils/gmm_utils.cc#L595-L651)
sorts members by cluster inside a data block, accumulates a local vector sum for
each cluster, and merges that sum under a cluster-associated mutex. The three
loops traverse local clusters, their members, and vector dimensions respectively.
The mutex protects global counts, distance sums and coordinate sums.

This is one optional source path. The installed ScaNN 1.4.2 benchmark is not
established to use this single-pass implementation. Another source function,
`RecomputeCentroidsSimple` (lines 1325–1397), uses four private sets of cluster
sums and then merges them. Neither path establishes that CPU loops produce one
CUDA launch per addition. The historical 54,503-launch profile belongs to our
PyTorch implementation and is not evidence about Google's CPU code.

Hypothesis: local grouping may leave very short runs when a 1024-sample block
contains many cluster IDs. At GPU scale, this can leave substantial global
aggregation and grouping overhead. Global cluster grouping trades a full sort
for longer reductions and uniquely owned outputs. Both costs must be measured.

## Data and precision

- LAION normalized FP32 1,000,000 × 512, K=2000.
- Reuse original-row-order assignments from the saved 20261022 LAION Ours index.
  The saved index's data manifest and the ANNS base array share the normalized
  data SHA256 `f74a5baa72fc3da1c10f766105ebc5ce071f08993ea5374cd20eebd726140bc2`.
  Check this hash and the sorted-ID permutation before execution.
- All methods accumulate FP64, count int64, output FP64 means. Empty clusters
  produce zero sums/means; this diagnostic does not update or reinitialize an
  existing center. Independent CPU FP64 `index_add_` provides reference sums.

## Three compiled GPU implementations

1. `sample_atomic`: threads process vector coordinates, directly atomically
   accumulate cluster sums; a separate GPU kernel accumulates counts.
2. `local1024`: GPU sorts labels inside each 1024-row block, discovers runs, then
   one warp per local run cooperatively sums dimensions and atomically merges
   the partial sum. Four warps per CUDA block. No CPU mutex is carried over, no
   Python per-cluster loop, no full local-run × dimension partial matrix.
3. `global_segment`: GPU globally sorts labels, obtains counts/prefix offsets,
   and reduces each cluster with independent 128-dimension tiles. Each sum has
   one writer. Sorting and all boundary preparation remain in the timed region.

The local variant is a CUDA reconstruction of the CPU organization, not an
official ScaNN GPU implementation. The global variant is a mechanism diagnostic,
not a substitute for the current anisotropic `update_batched` implementation.
These are fixed representative implementations, not an exhaustive search over
all GPU aggregation algorithms or kernel launch parameters.

## Timing and validation

- One idle V100; TCR environment; CPU thread limit 8 for reference checks.
- Two warmups/method; five formal trials/method, alternating forward/reverse
  order. Report synchronized host wall-time median and all original trials.
- Include grouping/sorting, zeroing, workspace allocation, sums/counts, mean
  normalization and final synchronization. Inputs/labels already reside on GPU.
- Exclude IO, H2D/D2H, JIT, initial index construction and reference validation.
- Separate five CUDA-event diagnostic trials: preparation; fused accumulation
  and global merge; normalization. Accumulation/merge cannot be split without
  changing these kernels. Diagnostics are not formal wall-time measurements.
- Separately reset PyTorch allocator peak statistics and measure active peak,
  incremental peak above resident inputs, and reserved peak. These are allocator
  measurements, not an `nvidia-smi` sampling peak. Outputs included in increment.
- Exact count equality; FP64 sum tolerances atol=1e-9/rtol=1e-11, mean tolerances
  atol=1e-11/rtol=1e-11. Log actual errors, labels/data hashes, source hashes.
- Correctness cases include tail blocks, empty clusters, a single occupied
  cluster, nonaligned dimensions and nondefault CUDA streams.
- Report logical atomics inferred from run counts, not hardware transaction or
  DRAM measurements. No claim of measured lock contention without counters.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 bash baseline/centroid_aggregation/run.sh \
  --output V100/index_build_optimization/20261127_centroid_aggregation/RESULTS.json
```

The runner refuses to overwrite an existing result. Choose an idle GPU and a
new output filename when repeating the authorized experiment.
