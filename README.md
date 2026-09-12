# ScaNN_RabitQ_Server

GPU approximate nearest-neighbor search combining ScaNN-inspired anisotropic IVF partitioning, 8-bit Extended RaBitQ quantization, and CUDA-optimized search.

## Repository contents

| Path | Purpose |
|---|---|
| `scann_indexing.py` | PyTorch anisotropic clustering / IVF partitioning |
| `gemini_quantize.py` | Extended RaBitQ residual quantization |
| `integration_copy.py` | Inline CUDA kernels, search pipeline, and benchmarking |
| `draw/` | QPS–Recall plotting scripts |
| `baseline/` | Baseline runners; current comparisons use cuVS IVF-Flat, cuVS IVF-PQ (8-bit), and Google ScaNN; older Faiss scripts are also preserved |
| `V100/` | Existing experimental result JSON files |
| `PROJECT_MEMORY.md` | Research context, architecture, results, evidence, and known limitations (Chinese) |
| `AGENTS.md` | Project maintenance and Git workflow |

The main comparison also includes cuVS IVF-RaBitQ. Its source tree and raw benchmark logs currently live separately in the working directory; see `PROJECT_MEMORY.md` for provenance. They are outside this initial upload scope.

## Data and reproducibility

The original workspace is `/home/lwx/`. Text2Image is the OOD dataset, associated with `kmeans_cache.pt`; SIFT is the non-OOD dataset, associated with `kmeans_cache_sift.pt`. Datasets and index caches are not included in Git.

Scripts retain their existing dataset paths. Before running, review the memory document and configure dataset/cache paths, query count, and output directory. The search extension now detects the visible GPU architecture; choose the GPU with `CUDA_VISIBLE_DEVICES` before Python starts. Its V100 build has been exercised by the self-join smoke tests.

The recorded main evaluation uses Recall@10 and batches of 1,000 or 10,000. Timing scopes and SIFT metric differences are documented in `PROJECT_MEMORY.md`; consult those details before making numerical comparisons.

The approved comparison uses **Ours, CAGRA and GGNN**, 1M base vectors,
independent batches of 1,000/10,000 queries and freshly computed cosine ground
truth. Build time and query QPS are reported separately. See
[`baseline/ANNS_CONFIRMED.md`](baseline/ANNS_CONFIRMED.md) for reproduction;
final results are in `V100/anns_confirmed/`: [QPS–Recall figure](V100/anns_confirmed/QPS_RECALL.png), [build times](V100/anns_confirmed/BUILD_TIME.png), and [report](V100/anns_confirmed/REPORT.md).

Earlier all-base kNN self-join experiments live in `V100/similarity_join/`. See
[`baseline/ANNS_PROTOCOL_REVIEW.md`](baseline/ANNS_PROTOCOL_REVIEW.md) for the
2026-09-12 protocol review: these are exploratory records, not accepted ANNS
comparison results. The revised independent-query protocol was approved by the user. See
[`baseline/SIMILARITY_JOIN.md`](baseline/SIMILARITY_JOIN.md) for CAGRA,
GGNN, NN-Descent, IVF-Flat, brute-force and our method's common evaluation protocol,
environment selection, timing boundaries and reproduction commands.
The `GRAPH_QPS_RECALL_*.png/.pdf` figures compare our method with CAGRA and GGNN;
companion plots also include index construction and direct NN-Descent graph generation.

## Version history

Each completed change to the tracked research files should be checked, committed with its purpose and validation, and pushed to the configured GitHub upstream. The root `.gitignore` restricts tracking to the selected project files because the working directory also contains unrelated projects and large datasets.
