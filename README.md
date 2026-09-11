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

This repository preserves the current research snapshot. Scripts retain their existing dataset paths and device/build settings. Before running, review the memory document and configure dataset/cache paths, query count, output directory, and CUDA target for the intended machine. The current search file contains `sm_86` while the historical baseline logs identify a V100; this snapshot has not been rebuilt or benchmarked as part of repository setup.

The recorded main evaluation uses Recall@10 and batches of 1,000 or 10,000. Timing scopes and SIFT metric differences are documented in `PROJECT_MEMORY.md`; consult those details before making numerical comparisons.

## Version history

Each completed change to the tracked research files should be checked, committed with its purpose and validation, and pushed to the configured GitHub upstream. The root `.gitignore` restricts tracking to the selected project files because the working directory also contains unrelated projects and large datasets.
