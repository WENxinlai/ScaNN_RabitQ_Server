# Full-partition GEMM routing ablation — approved 2026-12-02

User approved the concrete grid and explicitly permits investigating the previous
~1e-6 loss discrepancy through a complete trajectory. This permits observation;
it does not define a new automatic numeric/quality acceptance threshold.

T2I normalized FP32 1M×200, K2000, same actual seed100 initial centers from
partition_ablation.common. T=.1, maximum100 iterations, displacement tol1e-5,
empty-cluster retention, cached assignment, statistics refresh20 or moved>N/8,
statistics batch64, fused center update and solve256 with no explicit workspace
reuse remain fixed. One idle V100, independent processes in serial.

Five configurations, each three fresh partitions:
1. cuBLAS + previous 2D loss write (reference).
2. Previous all-fused FP32 SIMT GEMM/loss path, including partial row tiles.
3. Fused full4096-row tiles; original-shape cuBLAS+loss write for partial tail.
4. When changed centers<=1536 use(3), otherwise use(1). Route on shape, never
   iteration index. Threshold is fixed in advance between the previous observed
   early/late snapshots; no further threshold sweep this round.
5. Controlled ordinary KMeans as a same-session target reference.

Forward order, reverse order, forward order. Formal timer includes all
precomputations, allocation, all iterations, final reassignment, inverse-list
sort/counts and final GPU synchronization. Exclude file IO, common normalization,
H2D, imports/JIT, output hashes and quality checks. No quantization or query QPS.
Report individual runs, mean/sampleSD/median, active and reserved memory peaks.

Separate untimed audits compare each of(2/3/4) with(1) through100 iterations,
allowing both paths to follow their own assignments/updates. Record each round's
label mismatch, best-loss and center error, statistics error, changed-center
counts and route; respect each path's own stopping criterion. Record final
FP64-evaluated AVQ objective (FP32 eta operands, recomputed FP64 norm/dots).
Finite centers and valid labels are mandatory; bitwise mismatch is reported
and does not abort this approved investigation. All formal outputs saved to
ignored.cache, checks outside timing.

If final partitions differ, use saved centers/labels and independent query
prefix1000/10000, cosine exactGT, original25 top_c per batch, common FP32
inner-product routing with center-ID stable ties, compare candidate coverage@10
and mean/p95 scan size. Identical partitions reuse the same quality result.
This is a partition-quality diagnostic, not measured final ANN Recall or QPS.
No new search budgets, no automatic production adoption.

Code: baseline/assignment_gemm_dispatch/
Results: V100/index_build_optimization/20261202_assignment_gemm_dispatch/
Inputs/partition outputs/source snapshot: .cache/center_update_profile/20261202_assignment_gemm_dispatch/
