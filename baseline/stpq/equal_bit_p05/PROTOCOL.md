# P0.5: equal-resident-storage segment quantization

User-authorized offline quantization errors and resident-index bytes only. No
retrieval, cluster routing, recall sweeps, QPS, timing benchmarks, CUDA changes,
cuVS changes, root production edits or modifications to previous results.
TCR Python, single idle V100, detached serial dataset workers; TF32 and FP16
reduced-precision reduction off. Code/results only in the new P0.5 directories.

## Inputs and PCA

Reuse `pure_quant_comparison` inputs/partitions and its random 100,000 pairs and
all independent-query exact Top-100 pairs, verifying every SHA-256 through P0's
`verified_inputs`. Reuse P0's cached PCA after checking its input manifest, file
hash, sampled IDs and matrix hash against the successful frozen reproduction.
PCA is the same base-only, seed-100, 100,000-residual FP64 second-moment PCA.
GIST's ten zero rows are excluded from encoding; all their contributions are zero.

## Quantizer and estimator

For each nonempty quantized segment, independently draw seed-100 Gaussian QR
orthogonal rotation using P0's helper (FP64 QR, canonical diagonal sign, FP32
matrix). For rho=0.5+0.025*i, i=0..20, delta=2*rho*maxabs/2^B, use
u=clip(floor(o/delta)+2^(B-1),0,2^B-1); reconstruct delta*(u-(2^B-1)/2).
Select the maximum direction cosine with FP64 dot/norm statistics; ties keep
the smaller rho. Store packed u and FP32 s=||o||^2/<w,o>, w=u-(2^B-1)/2.
This is exactly the requested delta*||o||^2/<delta*w,o>, with delta canceled.
Zero denominator produces factor zero. Query estimate is FP32 s*sum(q*w).
There is no FP16 dequantization in these quantized segments. The FP16 head in
E2 uses its actual stored half values with a FP32 projected query.

The user confirmed CAQ: sequential coordinates, candidates {u-1,u,u+1} clipped
to the legal range, update dot/norm in O(1), exactly four complete rounds.
Current code wins exact ties; -1 is considered before +1. Recompute final dot
and FP32 s after all rounds. Test monotonic alignment and a scalar brute oracle.
No full-domain coordinate optimization, parallel/Jacobi update, query-trained
parameters, or early convergence stop replaces this definition.

The factor enforces <s*w,o>=||o||^2 before FP32 storage rounding. This algebraic
identity alone is not a proof of statistical unbiasedness for arbitrary queries
after data-trained PCA, clipping and CAQ. Report signed mean errors alongside
RMSE; do not claim a new unbiasedness theorem or infer one from one random seed.

## Frozen grid

E1: frozen H=256/192/160 for LAION/Cohere/GIST. P*=P blkdiag(Rhead,Rtail).
Run 8+8 clipping, 8+4 clipping, and 8+8 clipping plus four-round CAQ on BOTH
segments. Each quantized segment stores one FP32 factor per nonzero vector.

E2: H=128/160 for LAION, 192 for Cohere, 160 for GIST. Keep the original PCA
FP16 head (identity head block) to preserve its representation. Independently
rotate mid and far blocks: P*=P blkdiag(Ihead,Rmid,Rfar). Dmid runs 0..D-H
in steps of 32; Dfar=D-H-Dmid. Far bits=4/2/0, mid bits=8. Endpoint cuts are
included as degenerate controls; if Dfar=0 emit one configuration, not duplicate
bit labels. Empty or dropped segments store neither codes nor a factor. A
zero-bit segment contributes zero, but the full P* allocation is still counted.
Evaluate only cuts satisfying the exact resident budget; save all excluded cuts
and their calculated storage in GRID_EXCLUDED.csv. No CAQ in E2.

## Memory, errors, and reuse

Same strict metadata as P0: int32 originals and offsets, FP32 centers and norms,
full FP32 D-by-D P*, int64 physical-to-original and zero IDs. Actual packed segment
buffers and FP32 factors are counted; no rho, delta, original vectors, error-only
maps, decoded scratch or per-pair cache. Native budget/error uses full-precision
archived SUMMARY.csv values, not rounded text. Also report total effective and
coordinate-only bits/dim; these are not interchangeable.

Every unique segment is encoded for ALL nonzero base rows. Its fixed-pair score
contributions can be reused between cuts sharing exactly that segment. Record
segment IDs, packed-code/factor hashes, true tensor sizes and quantizer statistics.
This avoids repeated encoding without selecting or subsampling the error pairs.
FP32 segment projection is q@(P_block@R_block); the concatenation is P*. Record
full P* orthogonality (<1e-5) and hash for every configuration. No online kernel
performance is inferred from this offline implementation or its evaluation layout.

Truth and estimates are FP32; errors, squared errors and sums accumulate FP64.
Save raw per-block SSE and signed error sums, permitting exact aggregation checks.
Pass requires native-or-smaller resident bytes AND strictly lower neighbor RMSE.
No recall gate belongs to P0.5; passing does not supersede P0's recall limitation.

## Delivery and isolation

RESULTS.csv, REPORT.md, AUDIT.json plus grid, inventories, raw error blocks and
optional PNG. CPU/GPU packing, quantizer, factor-identity and CAQ tests precede
the formal grid. Protect prior code/results by before/after SHA-256, preserve all
other uncommitted work, and commit/push only these new directories. Keep this
protocol/report as the handoff under the user's narrower new-files-only boundary.
