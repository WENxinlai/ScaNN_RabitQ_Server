# FP32 GEMM + anisotropic loss fusion — approved 2026-12-02

T2I normalizedFP32 1M×200/K2000; one idle V100, serial work. Fixed actual
seed100 trajectory from current cached assignment/fused update/solve256,
T=.1, max100/tol1e-5, refresh20 or migrated>N/8, final reassignment unchanged.
Snapshot rounds1/21/50/100 **before assignment**: same centers, old centers,
old loss cache, input norms/eta; reproduce the reference trajectory only once.

Three paths: cuBLAS + 2D store (reference); custom FP32 SIMT GEMM + same 2D
store; identical custom GEMM with fused loss/cache-store epilogue. All include
full-cache argmin and metadata preparation. Fixed sample tile4096, custom
output64×64/depth8,256threads, FP32 FMA accumulators. No precision conversion.

Persistent full loss cache and reference snapshots prepared outside operator
timing, including round1. Each call includes dynamic dots/selected centers/norms,
min outputs and metadata; no reuse of dynamic dots buffer across calls. Restore
old cache/old centers before every trial, synchronize, then time the assignment
through final GPU labels/losses synchronization. Exclude IO/H2D/JIT and snapshot
restore. This is an assignment-operator experiment, not full partition timing.
Two warmups each; five trials forward order and five reverse order (ten samples
per path per snapshot). Report median/IQR, forward/reverse medians. Record peak
allocated/reserved separately, including the persistent tensors (break out the
snapshot overhead). Profiling separate, actual kernel durations only.

Check full cache and output labels/losses against reference; also compare
separate versus fused custom GEMM exactly. Chunk checks to bound workspace.
Use FP64 dot/loss error reference on fixed seed100 1024 rows × all changed
centers (sample rows, no sampling of centers), and inspect differing labels.
Never infer algorithm correctness solely from identical argmin. Small boundary
checks include partial row/column/depth tiles, sparse/zero changed centers and
nondefault streams. New arithmetic path can differ from cuBLAS; record error,
do not silently relax acceptance. Only if complete cache and outputs are
bitwise identical can the three-repetition full-partition gate proceed; if
not, stop adoption, report, and agree numeric/query-regression criteria first.

Artifacts: V100/index_build_optimization/20261202_assignment_gemm_fusion/.
Large traces and source snapshot: .cache/center_update_profile/20261202_assignment_gemm_fusion/.
No RaBitQ or query tests in this round. No parameter tuning.

## Conditional full-partition gate

This gate is conditional, and was NOT passed: iteration100 has 92,075 differing
cache values, despite identical labels. The full-partition runner stopped at
its pre-launch gate; no full-partition trial ran. The following describes the
authorized conditional scope, not completed work: same three paths, each three
fresh full partitions; both custom paths would first run trajectory checks. Same input/initial IDs,
T=.1/max100/tol1e-5, cached assignment, delta refresh20 or migrated>N/8,
statistics batch64 and solve256, no explicit solver workspace reuse.
Timing includes precomputations/workspaces, every iteration, final assignment,
inverted-list sorting/counts, synchronization. Exclude IO/normalization/H2D/JIT,
output hashing/saving. No quantization or query. Serial independent processes,
order reference/separate/fused then reverse then forward; all100-round final
output hashes must match previous b256_0. The stopped gate log is under full_partition/; no build-time result is present. Source code
for the conditional runner was added after fixed-input queue audit completed.
