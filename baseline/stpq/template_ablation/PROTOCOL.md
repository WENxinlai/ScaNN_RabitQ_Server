# CPU base-only template ablation

User-requested offline accuracy/model evaluation, no retrieval or timing benchmark.
No GPU library imports or device access; CUDA_VISIBLE_DEVICES is empty. Runtime
file-open allowlist permits only SPECTRA_ONLY, SPECTRA_PROVENANCE, allocator's
SELECTION_LOCK, frozen allocator source, and base/partition/PCA caches. Query/GT
and /dev/nvidia access are explicitly denied by self-tests before reading input.

Fourteen bit widths 2..15 use exact P2-A 8192x256 seed100 Gaussian calibration;
4/7/8/10 constants and all nine P2-A selections must reproduce exactly. Integer
codes >=14bit use int32. b16 is FP16, zero theoretical error/no scale. Packed
integer representations are roundtrip-checked and actual payload sizes verified.

All positive 32D partitions, all descending integer 2/3-tier widths 2..16, eta
.65/.70/.75; uniform8 and eleven fixed templates also reported. Ours retains
P2-A A-first-if-better-than-uniform policy, not an arbitrary best-of-two policy.
Primary unconstrained gap uses no-eta lower bound; h/hm bounds are also separate.
Feasible configurations are saved in FEASIBLE_GRID.csv.gz. This is not an
unrestricted per-dimension bit-allocation optimum.

At eta .70, measure 10000 base residuals selected from nonzero base IDs with
seed100 (same IDs for all schemes). Frozen choices: uniform8, best two-tier,
Ours and the other fixed template if feasible, first three feasible neighbors
in order 9/8/7,10/8/6,12/8/6,12/8/4, and best three-tier h/hm. Lock choices before
reading real residuals; never choose templates using measured reconstruction.
QR rotations: numpy default_rng(seed100+segment_index), standard normal FP64,
positive-diagonal QR, same matrix for equal segment size/index across schemes.
Rotate all segments including FP16 as user requested. Quantizer input FP32,
cosine objective FP64, scale/reconstruction FP32; raw FP16 rounding for b16.
Residual/PCA/inverse transformations evaluated in FP64; actual reconstruction
SSE in original coordinates divided by original residual energy, with projected
SSE also retained. No query-conditioned beta correction is applied to MSE, but
resident() includes original metadata and beta allocations unchanged.

Correlations deduplicate identical configurations; report Spearman, Pearson,
log-Pearson and pairwise rank agreement. One fixed sample/rotation seed is a
limited reconstruction validation, not a retrieval-accuracy or runtime claim.
