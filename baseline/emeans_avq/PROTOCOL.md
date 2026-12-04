# E-means + residual PQ/AVQ: SIFT first experiment

Status: user approved SIFT only on 2026-12-04. T2I is deferred. Original implementation files are preserved.

## Question and controlled comparison

Does replacing iterative anisotropic IVF training with ordinary E-means partitioning plus noise-shaped product encoding produce a useful build/query/quality tradeoff? First isolate encoding: all main variants share the **same coarse centers, labels, codebooks (where applicable), routing and scan geometry**.

1. `E-means+FP16`: store original normalized vectors in FP16.
2. `E-means+PQ`: independently choose the nearest residual codeword in each subspace.
3. `E-means+AVQ`: initialize with those PQ IDs; adjust IDs under the anisotropic objective while keeping the codebook fixed.
4. `AVQ predecoded`: reconstruct the AVQ vectors into full FP16 storage once; query with the same FP16 scan. A decoding-cost diagnostic, not compressed storage.

AVQ stores **one uint8 codeword ID per 2D subspace**, with shared FP16 codewords. For SIFT D128 this is 64 bytes/vector (4 bits/dimension), versus 256 bytes/vector for FP16. The compressed query reconstructs 16 candidate rows directly into shared memory, then performs FP16 WMMA with FP32 accumulation and fused local top-10. It does not hold a permanent N×D reconstructed matrix. Full-dimensional reconstruction is only variant 4.

## Fixed workload and implementation

- SIFT 1M×128 normalized FP32, 2000 clusters; independent query prefixes 1000/10000; cosine exact GT, k=10. Reuse and verify the existing data/GT hashes.
- Single idle V100, jobs in independent processes, serial. TCR Python/Torch environment. No baseline rerun.
- Official E-means tensor module from the existing `faiss_e_means/contrib/e_means` source: native FP32 (`QuantizedEmeans`, `quantizer=None`, `assignment_backend=native`), seed100, 5 epochs, then L2 reassignment to final centers. Record its actual recipe and source hashes. E-means still has epoch/batch iteration; no claim that iterations disappear or theoretical complexity necessarily decreases.
- 64 global residual subspace codebooks, each 256×2. Base-only seed100 sample100K, 20 ordinary Lloyd rounds, empty codewords retain old values. FP32 training, freeze codewords to FP16 before both encoders.
- Stored coarse center precision is FP16 for reconstruction; residuals are `x - float(center.half())[label]`. The **common router uses FP32 coarse centers** and FP32 inner product. This small reconstruction precision convention is shared by PQ/AVQ.
- AVQ threshold0.2, max10 coordinate sweeps. With unit SIFT vectors, eta=(128−1)×.2²/(1−.2²)≈5.291667. Original vector direction is used to weight residual reconstruction error. Start with PQ, visit subspaces in descending initial PQ error; retain old code on equal cost, reject increases in total parallel-error square, stop if a sweep makes no change. This follows ScaNN's public noise-shaping policy; it is an independent GPU implementation, not a claim of binary equivalence to official ScaNN.
- Encoding uses a new FP64-statistics CUDA kernel, one block/vector and candidate words parallel across threads. Correctness checks against vectorized PyTorch and independent scalar NumPy. CUDA FP64 stats avoid allowing a silent precision change to drive the ablation.
- All four query variants use q32/128-thread D128 layout, histogram task preparation, the same coarse candidates and fused local/global top10. This shared layout supports the new decoder and gives a controlled first comparison; it is not a new claim about the fastest possible FP16 backend. No original-vector refinement.

## Measurement

- 3 fresh coarse/codebook builds. Within each repeat common work is timed once and reused to control inputs; separately fresh PQ/AVQ encoding and per-variant layout. Report common and exclusive stages and their **additive prepared-index cost**. This is not three separately timed end-to-end wall-clock pipelines. Raw FP16 total = coarse+layout. PQ/AVQ total = coarse+residual prep+codebook training+encoding+layout. Predecoded diagnostic additionally includes decoding/layout preparation.
- Build timing starts with normalized FP32 base already on GPU. Includes random initialization, final reassignment, codebook generation, allocations, encoding, sorting/layout preparation and synchronization. Excludes file IO, common normalization/H2D, imports/JIT, output hashing/saving and quality audit. Each repeat is a fresh process.
- Peak active/reserved Torch memory recorded by stage after synchronization and reset; full pipeline active peak is the maximum of required stages. Measurements include resident base/shared build inputs, exclude extra audit outputs and prior variant tensors. Not a claim of NVML process-level exact peak. Index storage sums distinct storages required for querying.
- Query: all 25 historical SIFT top_c values for each batch, warmup2 then3×3 average wall-clock timing with synchronization. Includes FP32 routing, FP16 conversion, dynamic routing/workspaces, compressed decoding when used, scan, final top10. Excludes IO, initial transfers, GT, JIT and build. Alternate method order across budgets; >8% timing variation triggers one reverse-order recheck with all raw timings retained.
- Packed AVQ vs predecoded: verify IDs/scores equal at every formal budget. Raw/PQ/AVQ: valid/nonduplicate IDs, Recall, common exact-GT candidate coverage and actual candidate count. A lower anisotropic loss alone does not establish higher Recall.
- Quality audit on fixed seed100 10K base rows: PQ/AVQ objective, parallel/reconstruction errors, code changes. These are separate from timing. Small dense-query oracle and million-input sample audits check the code and query meaning.
- Host monitor records GPU state and stops the suite upon a foreign process on the chosen device; no competing jobs are terminated. Results remain pending/failed if a gate fails.

## Artifacts and interpretation

- New implementation only: `baseline/emeans_avq/`.
- Results: `V100/emeans_avq/20261204_sift_v1/`.
- Large indices/source snapshots: `.cache/emeans_avq/20261204_sift_v1/` (not committed).
- Main PNG: FP16/PQ/AVQ QPS–recall, x=`recall@10`, y=`QPS`, logarithmic y; descriptive method labels are essential for this ablation. Separate decode-cost and build/storage plots. No PDF or faint scatter.
- Older ScaNN+FP16/RaBitQ results remain separate references; different coarse partitions/backends prevent attributing their difference to AVQ.
- Success is empirical: compare PQ vs AVQ at matched recall, scan budget and memory, and compressed AVQ vs FP16/predecoded. Report saturation or regressions, including an AVQ route that is slower or has lower Recall. Do not fabricate missing high-recall points.

## Algorithm source references

- ScaNN `asymmetric_hashing_impl.cc`: `ComputeParallelCostMultiplier`, `ComputeResidualStatsForCluster`, `InitializeToMinResidualNorm`, `OptimizeSingleSubspace`, `IndexDatapointNoiseShaped`.
  https://github.com/google-research/google-research/blob/master/scann/scann/hashes/internal/asymmetric_hashing_impl.cc
- `asymmetric_hashing2/indexing.cc`: `HashWithNoiseShaping(maybe_residual, original)`, product reconstruction.
  https://github.com/google-research/google-research/blob/master/scann/scann/hashes/asymmetric_hashing2/indexing.cc
- E-means checkout provenance, source hashes and runtime recipe are saved in SOURCE_LOCK.json and each build result.
