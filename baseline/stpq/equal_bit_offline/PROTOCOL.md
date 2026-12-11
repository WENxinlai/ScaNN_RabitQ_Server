# P0: fixed-partition equal-storage offline validation

Authorized scope: the user's complete P0 A/B/C matrix. No throughput or latency
benchmark, CUDA changes, clustering, or writes to prior result directories.
Run `python -m baseline.stpq.equal_bit_offline.queue --gpu 6` detached with TCR.
All GPU work runs serially; a foreign process stops only our own worker.

## Data and numerical conventions

Reuse pure_quant_comparison inputs, partitions and pairs, verifying SHA-256 for
every input, centers, labels, pair archive and pair-ID arrays. PCA uses the same
100,000 nonzero-base residual samples (seed 100), FP64 uncentered second moment
and descending eigenvectors, stored FP32. No query training of PCA. GIST's ten
zero vectors are not encoded and have exactly zero estimated IP. Zero queries
return canonical IDs 0..9, as in the prior wrapper.

Pure error uses FP32 query projection, FP16 decoded operands, FP32 dot products
and FP64 squared-error accumulation, identical to the archived estimator.
Retrieval uses FP16 projected queries and decoded heads/tails with FP32 arithmetic;
it is an offline mathematical simulation, not a bitwise reproduction of CUDA
WMMA's reduction order. Full FP16 uses original-coordinate FP16 operands and the
same FP32 L2 cluster router. Ties use ascending original ID. Every routed cluster
is exhaustively scored, then local K, global R, tail reranking and Top-10.
Routing is called independently at each top-c; differing tie order/sets are retained.
Local scan reuse operates on their union, never on assumed route prefixes.
TF32 and FP16 reduced-precision reduction are disabled.

## Grid and adaptive selection (fixed before formal evaluation)

A: sym15/midrise16/asym16, groups 32/64; LAION H=128/160/192/256,
R=128/256, local K=32; Cohere H=192/R=128/K=32; GIST H=160/R=64/K=16.
B: for each dataset/H choose two A tail configurations: prefer configurations
within native resident storage, then lowest neighbor RMSE, resident bytes, ID.
If none fits, retain the two lowest-error configurations as diagnostic controls.
Apply tail-only Gaussian QR rotation (seed 100), alpha off/on, same R grid.
C: frozen H=256/192/160 for LAION/Cohere/GIST; both-block rotation. Head
sym255/midrise256, per-vector/group64 scale. Tail4 uses the best B choice at
that H (same selection rule, including alpha); tail8 is sym255, group32/64,
alpha off. Thus C has 12 configurations/dataset, with both LAION R values.
These choices clarify unspecified adaptive ranking; the query-set selection is
exploratory and must not be claimed as held-out validation.

Top-c: LAION 24/32/48 (main 32), Cohere 64/96/128 (main 96), GIST
48/64/96 (main 64). Preserve all over-budget controls, including frozen STPQ.

Actual nibble packing: low nibble first, high nibble second; final odd dimension
occupies one byte with unused high nibble. Codes are rounded nearest-even using
the stored FP16 scales/offsets; tiny nonzero scales clamp to minimum half subnormal.
Asymmetric extrema exclude padded dimensions. Decoded values round to FP16.
Alpha is the requested per-vector least-squares scalar stored FP16 and applied
to the decoded-tail dot product; a scalar does not change the tail's angle.

## Storage and gates

Count exact encoded tensor sizes plus the prior query-required metadata layout:
int32 originals/offsets, FP32 centers/center norms/P*, int64 physical-to-original
mapping and zero IDs. Exclude original base, inverse quality maps, routing results,
decoded scratch and offline evaluation buffers. Include asymmetric offsets and
alpha. This is resident-index storage modeling, not allocator/process peak.

Code bits/dim and total effective bits/dim are separate. The user's authoritative
fairness gate is resident <= archived native individual resident; literal <=8
effective bits/dim is additionally reported, not silently substituted for that gate.
Native reference numbers come from full-precision archived SUMMARY.csv, not rounded
REPORT text. Pass requires native-or-smaller storage, strictly lower neighbor RMSE,
and <=0.20 percentage-point recall loss versus same-route Full FP16 at main top-c.
Native errors/storage are archived references, not newly measured native runs.

## Audit and delivery

CPU and GPU unit tests plus all three frozen-STPQ reproductions must pass before
the formal grid. Frozen resident bytes must match exactly; RMSE relative tolerance
5e-5 or absolute 1e-9 accommodates floating reduction variation. Save actual deviations.
P* orthogonality max error <1e-5. Record source, protected-file, data/partition/pair
hashes and raw pair-block SSEs. Preflight is diagnostic and does not replace grid
records. Results retain every attempted configuration and failure in the queue log.
ALL_RESULTS.csv contains configuration x top-c x R; Full FP16 baseline rows have
no pure-quantization RMSE. PASSING_CONFIGS.csv contains only main-budget passing
configurations. Figures, if generated, use measured points only and PNG format.

No original datasets, pair IDs, PCA caches or encoded indices enter Git. Restrict
this task's commit to the new code and new result directory, preserving all other
working-tree changes. Root project memory is not edited under this task's narrower
explicit staging and code boundaries; this protocol/report are the task handoff.
