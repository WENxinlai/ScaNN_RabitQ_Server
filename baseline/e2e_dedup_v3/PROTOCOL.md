# P2-B confirmed protocol

The user confirmed the detailed timing and grids on 2026-12-12 (Asia/Taipei).
Fixed history S, independent Q, cross-S duplicate detection only; never Q–Q deduplication.
Precomputed normalized FP32 embeddings. Ground truth uses FP64 cosine of original vectors;
Cohere statistics exhaustively scan every base–query pair. Thresholds are locked before method measurements.

Host FP32 query to host flags, retained query IDs and witnesses. Includes transfers, routing,
retrieval and FP64 witness verification; excludes build/JIT and correctness audits.
Every point: forward and reverse grids, each 2 warmups and 5 formal calls; median and IQR
of all 10 observations. No discarded outliers. GPU timings require an otherwise idle V100.

LAION Q1000/10000 tau0.90; GIST Q1000 tau0.90/0.95; Cohere Q1000/10000 tau0.925/0.95.
Ours top_c=1,2,4,8,16,24,32,48,64,96,128,256,512,1024,2000.
R: LAION=32,64,128,256; Cohere=32,64,128; GIST=16,32,64,128.
local_k=32/32/16. Actual R is capped by top_c*local_k; duplicate effective budgets remain labelled.
P1 representations and modes are frozen: LAION 128D10b+128D8b+256D7b mode0;
Cohere 192D16b+192D8b+384D4b mode0; GIST 160D16b+448D8b+352D4b mode2.
GPU spherical KMeans K2000, seed100, 20 iterations, all base rows. Shared L2 routing in both
partition variants; per-partition base-only PCA and identical quantization algorithms/bit allocations.
Compact resident index and complete dedup GPU footprint (including FP32 verification base) are separate.

NeMo Cohere K=8000,4000,2000,1000,500,250,125,64,32,16,8,4,2,1; original official
KMeansStage and cached-history adapter, 300 iterations, batch1024 pairwise kernel. Preserve S–S
computation and memory-preflight failures; no algorithm substitution. One fresh build per K.
SemHash Cohere ef=1,2,4,8,16,32,64,100,128,256,512 × k_init=1,4,16,32,64,100,128,256.
USearch M16/efConstruction128, skip-record-exact, native candidate expansion and cosine rescoring.
GIST tau0.95: historical graph was not saved. User authorized rebuilding and saving one graph,
then on that same graph rerunning original ef×k_init={1,2,4,8,16,32,64,100}² and adding
ef={128,256,512}×k_init={64,128,256}. Within-graph before/after conclusions use only these measured points.
Other requested NeMo/SemHash LAION/GIST points reuse the unmodified archived presentation CSV.

Partition ablation: LAION Q10K tau0.90 and Cohere Q10K tau0.925, identical top_c/R grids,
identical v3 kernels and L2 routing. cuVS fit/predict uses public APIs with native sampling
seed137/max training rows512K/20 iterations. A fresh partition is hashed, checked against FP64
L2 assignment and frozen throughout its complete query grid. Initial historical-byte equality
gate was rejected by evidence: even two unmodified native exports differ, including after cluster
ID alignment (setup/PARTITION_DIAGNOSTIC.json and PARTITION_ALIGNED_DIAGNOSTIC.json).
The fresh measured partition is not represented as the historical cached partition.
The user explicitly confirmed this revised policy on 2026-12-12 after the automatic review
rejection; the native partition worker requires setup/PARTITION_POLICY_APPROVAL.json.
Partition timings exclude quantization, and complete build timings include it.

Outputs are isolated; caches never enter Git. Strict measured-point Pareto only, PNG only.
