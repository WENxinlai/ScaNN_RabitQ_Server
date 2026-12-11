# P0.6: fixed-partition equal-resident-storage offline validation

Authorized: LS half-integer quantization, center-residual beta, segment rotations,
error/storage grid, selected ablations and one frozen-budget recall check. No QPS,
CUDA or production changes; no prior-result writes or use of V100/polished.
TCR Python; TF32 and reduced-precision FP16 reduction disabled. Single idle V100,
detached serial workers, foreign-process guard. Code/results only in new P0.6
directories; any large cache belongs to ignored .cache/stpq/equal_bit_p06.

## Inputs and estimator

Reuse P0.5/P0 input, native K=2000 partition, PCA and pair manifests. Verify base,
query, GT, centers, labels, PCA sample/matrix and random/Top100 pair SHA-256.
No re-clustering/re-training. GIST ten zeros excluded from encoding; estimates zero.
Each non-FP16 segment gets its own seed-100 Gaussian QR rotation, merged into P'.
FP16 head columns remain unchanged. Orthogonality maximum error <1e-5.

For b bits use w=u-(2^(b-1)-0.5), u=0..2^b-1. For 41 rho values
0.55+0.45*j/40 use delta=2*rho*maxabs/2^b and
u=clip(floor(x/delta)+2^(b-1),0,2^b-1). Choose maximum positive cosine using
FP64 sufficient statistics; ties retain lower rho. Store alpha=<x,w>/||w||²
as one FP32 scale per segment. This is ordinary least-squares reconstruction,
NOT P0.5's norm²/dot estimator and NOT by itself a statistical-unbiasedness proof.
No CAQ. True compact 2/4/5/6/7/8/9/10-bit LSB-first streams, not padded uint16
indices; each row occupies ceil(segment_dim*b/8) bytes. FP16 head is stored half.

Beta is computed from the COMPLETE stored representation, including FP16 head
rounding: beta=<c,r>-sum_k <c*P'_k,hat_z_k>, r=base-c (FP32 residual).
Compute these build-only dot products in FP64, then store a single FP32 beta per
encoded vector. Quantized hat_z is alpha*w; its ideal product uses the stored
FP32 alpha and exact half-integer w. Score is FP32 <q,c>+sum_k <q*P'_k,hat_z_k>+beta.
The ideal algebra is <q,c>+<q-c,hat_r>+<c,r>, with error
<q-c,hat_r-r>. It is not <q-c,r> exactly. No centering of the Stage 1 query.

## Frozen grid and storage

A, 32-dimension-aligned mid cuts from 0 to D-H inclusive (endpoints diagnostic):
- LAION H64/96/128, Mid8, Far6/5.
- Cohere H192/160/128, Mid8, Far4/5.
- GIST H160/128, Mid8, Far4/2.
If far dimension is zero emit one endpoint, not duplicate bit labels.
B, LAION only: 256x9 + 256x7; 128x10 + 128x8 + 256x7.
All grid points have rotations and FP32 beta. Evaluate every candidate within the
exact archived native resident budget; retain excluded cuts with full byte counts.
Named examples are subject to the same budget and are never granted an exception.

Count packed codes, per-segment FP32 scales, one beta per nonzero vector, int32
originals/offsets, FP32 centers/norms/full P', int64 original-ID and zero maps.
No base, build workspace, labels/inverse maps used only for quality, pair-score
caches or decoded scratch. Code bits/dim and total effective bits/dim are separate.
Actual full-base code/scale allocations are checked against inventory; metadata
shapes follow the previously audited resident query layout. Native references
use full-precision archived SUMMARY.csv, not rounded report thresholds.

## Selection, controls and recall

Core pass: resident <= native AND neighbor RMSE < native. Evaluate fixed 100k
random pairs and all query x exact Top100 pairs; FP32 truths/estimates and FP64
SSE/signed-error sums. Record random and neighbor ratios to native.
Best = smallest neighbor RMSE, then resident bytes, then config ID. For each
dataset's best passing grid configuration, evaluate three matched controls:
no-beta/no-rotation; beta/no-rotation; beta/rotation. If no grid point passes,
use the best failed point explicitly as diagnostic. Keep dimensions, bits and LS
estimator unchanged. Additionally assess FP16 beta on that same selected point.
Shared segment encodings/pair contributions can be reused exactly; each unique
segment is encoded for ALL nonzero base vectors, with hashes and counts saved.

The user confirmed one recall check at LAION (top_c,R,local_k)=(32,128,32),
Cohere=(96,128,32), GIST=(64,64,16), full 10k/10k/1k query sets. Select the best
passing A per dataset, and best passing LAION B. If none passes in a line, record
not eligible rather than relaxing the gate. Recompute same-route Full FP16 baseline.

Stage 1 retains original FP32 L2 routing and FP16 projected query/head operands,
FP32 accumulation, per-cluster local_k then global R. B heads are decoded to half
only for this candidate scan (new head loaders would be required in a CUDA port).
Beta is NOT used to change Stage 1, its queries, or candidates. Stage 2 recomputes
the FULL current FP32 estimator on Top-R, including head and beta, then Top10.
This deliberately assesses the new LS/beta estimator, rather than using the old
int8-tail kernel's half-dequantization or reusing rounded coarse scores. This is an
offline simulation, not a bitwise CUDA-kernel reproduction. Ties use original IDs;
zero vectors are appended with score zero and zero queries use canonical IDs 0..9.
Save candidate coverage, final Recall, Full FP16 Recall and loss in percentage
points. The confirmed P1 reference is loss <=0.20 pp in addition to the two core
gates. Quantization-only success is not an end-to-end or performance claim.

## Audit and delivery

CPU/GPU tests: bitstream scalar oracle including cross-byte 9/10-bit codes; 41-rho
oracle, LS normal equation, beta identity/zero handling, block orthogonality/head
preservation, tie-safe two-stage selection. Test before formal grid.
Deliver RESULTS/PASSING_CONFIGS/AUDIT/REPORT plus raw SSE/inventories, recall and
ablation CSVs. P06_TRADEOFFS and ABLATION_BETA_ROT are PNG only. Show strict
non-dominated measured Pareto points without smoothing or interpolated curves.
Protect existing code/results by before/after hashes; preserve other worktree
changes. Commit/push only the new directories. This protocol/report is the task
handoff under the user's explicit isolated-output boundary; root memory is not edited.
