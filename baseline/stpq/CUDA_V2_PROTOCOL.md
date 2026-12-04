# CUDA v2 confirmed grid — 2026-12-04

Changes remain under baseline/stpq; original production files and v1 results preserved.
GPU4 V100, independent processes serial. SIFT1M batch1000/10000, GIST1M batch1000;
LAION image990448 base (source rows [0,990448)) plus independent10000 image queries
(rows [990448,1000448)), batches1000/10000. New LAION partition/PCA uses base only:
ordinary GPU KMeans K2000/seed100/100K training/20 rounds, final full assignment;
new normalized cosine exact GT, 8 FP64 audits. No old LAION graph/partition used.
SIFT/GIST reuse v1 fixed partitions/PCA. Normalized FP32 inputs, cosine GT, k10.

All scenarios top_c16/24/32/48/64/96/128. SIFT head64, local12/16, R64/96/128;
GIST head160/R64 local16/32/64; LAION head256/R128 local16/32/128.
Keep v1 local16/32/R references. Fixed-index controls FP16/RaBitQ, GIST additionally
full-D FP16 with both query/candidate K-tiling64 and same32query/2warp geometry.
Matched-input fused/unfused merge/rerank measured for every v2 configuration.
Warmup2, 3 groups of 3 calls, synchronized wall time; reverse order repeat.
GPU FP32 query -> GPU IDs/scores, all query preprocessing/routing/dynamic allocation/
scan/merge/rerank counted. Exclude IO, H2D/D2H, GT, JIT and static preparation.
Index preparation and actual resident tensor bytes reported separately. CUDA events
independent of formal timing. Same candidate numerical tests precede timing; full
query IDs/Recall and independent PyTorch checks; unstable points rechecked in reverse.
All points retained, target Recall>=.95 (GIST>=.90); no interpolation or fabricated points.

Stage1 ptxas register/spill report retained. local32 moves to shared storage only if
substantial spilling is observed. Fused merge uses one block/query, a shared heap over
already sorted cluster lists, then four-warp tail scoring without a global Top-R buffer.
No claim that fusion necessarily improves throughput until measured.

Adaptive fallback: dimension>=256 plus a configurable spectral-energy threshold.
No threshold is fitted to test queries. Absent an independently calibrated threshold,
default safely to FP16; configure a threshold only with a separate calibration result.
SIFT falls back to FP16 if v2 fails to exceed it; no further128D tuning in this round.
Resident bytes for adaptive deployment count the representation(s) actually retained.
