# P0.6b: confirmed minimal offline Stage 1 investigation

The user explicitly confirmed the following three choices in this conversation:
two largest-head lowest-error candidates plus the previous best for Cohere/GIST;
60 recall points including proportional local_k increases; LAION coarse scores
use the first 256 dimensions of both B representations. No timing or QPS.

Inputs, fixed native cuVS partition, PCA/rotations, stored codes/scales and original
random 100k / full-query Top100 pairs are hash-verified against P0.6. No clustering
or 159-point quantizer sweep. Only eight selected representations are restored.
P0.6 is loaded in an isolated Python module with output redirected to P0.6b;
historical source, results, production and cuVS/CUDA files remain read-only.

| Dataset | Selected head/mid/far dimensions (bits) | top_c | (R, local_k) |
|---|---|---:|---|
| LAION | 128(10)+128(8)+256(7); 256(9)+256(7) | 32 | (128,32), (256,32), (256,64) |
| COHERE | 192/192/384; 192/160/416; 160/288/320 (16/8/4) | 96 | (128,32), (256,32), (256,64) |
| GIST | 160/480/320; 160/448/352; 128/576/256 (16/8/4) | 64 | (64,16), (128,16), (128,32), (256,16), (256,64) |

Every budget runs beta_head off/on: 12+18+30 = 60 points. Full independent query
sets: 10k/10k/1k. Ground truth is the same exact Top10. Full FP16 reference is
reused from P0.6 after exact input and L2 route hash checks, not re-benchmarked.

Stage 1 uses FP16 projected queries and FP16 decoded head operands, with FP32
accumulation and q·center added in FP32. beta_head is computed against the actual
decoded FP16 head (including its rounding), from FP64 c·r minus the reconstructed
head contribution, then stored FP16. It is added BEFORE per-cluster local_k and
global Top-R selection. Unused dimensions are zero in the head reconstruction.
LAION's 256D consists of its first two segments for the three-segment representation
and only its first segment for the two-segment representation.

Stage 2 recomputes the complete P0.6 quantized representation in FP32 on Top-R,
adds only FP16 beta_total and never beta_head; it does not reuse the coarse score.
The eight configurations' full-pair FP16-beta errors are recomputed without changing
their quantizers. RMSE uses FP32 scores/truth and FP64 squared-error accumulation.
FP16 beta precision is measured, not assumed lossless.

Both FP16 beta arrays are stored even in the off ablation. Their combined 4B per
encoded vector exactly replaces the prior FP32 beta. All packed codes/scales,
centers, full transform and audited index metadata retain the P0.6 byte accounting.
The full decoded head buffer used by this offline simulation is temporary workspace,
not an additional proposed resident index. No actual fused kernel is implemented.

For a fixed head, each beta mode scans once at maximum local_k. Smaller local_k
and R points are exact prefixes/merges with original-ID tie breaking, checked
against independent direct truncation. Shared heads reuse this same exact scan.
Old unchanged Stage 1 configurations additionally verify archived candidate hashes.
GIST's ten zero vectors and zero-query tie handling retain the previous convention.

Metrics: actual required resident bytes; full neighbor RMSE/native; GT hits in R;
final Top10 hits; total loss vs Full FP16; Stage 1 loss; Stage 2 net loss. Losses
are calculated from integer GT-hit counts. Passing requires <= native bytes,
neighbor RMSE strictly below native and <=0.20 pp total recall loss.

Use TCR Python, disable TF32 and FP16 reduced-precision reduction. Detached serial
workers on a freshly checked idle V100; if another GPU process appears, stop only
our worker and retain partial evidence. No automatic sharing for this recall task.
CPU/GPU tests precede the formal grid. Deliver raw CSV/JSON and REPORT; no new plot
is necessary for this minimal check. Record all failures without discarding points.

P0.6 loss attribution correction: Stage 1 explains approximately 99.0%, 95.1%,
86.5% of the respective LAION/Cohere/GIST losses; the 95% statement does not apply
to GIST. No QPS benefit is implied by an offline recall pass.
