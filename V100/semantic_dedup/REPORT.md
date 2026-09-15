# Semantic deduplication cached-cluster evaluation

Date: 2026-09-15. Single Tesla V100 (GPU1), cosine, 1M base vectors. SIFT uses `kmeans_cache_sift.pt`; T2I uses `kmeans_cache.pt`. Pairwise computation follows NeMo Curator's ranked earlier-row-only rule within each cached cluster. The reported time starts after host loading/normalization and ends after GPU synchronization of pairwise maxima; it excludes k-means, embedding, file I/O and removal export.

The 1M cached reference results are in `SIFT_cached.json` and `T2I_cached.json`. PNG plots are `REMOVAL_RATE.png` and `PAIRWISE_TIME.png`.

A native NeMo Curator run was not completed: the current PyPI GPU extra resolves a large RAPIDS/PyTorch stack and stalled while building `pylibcugraph`; no native NeMo timing or accuracy claim is made here. Thus these are the common-rule/reference results, not an Ours-vs-NeMo end-to-end comparison. A valid Ours comparison requires the rank-aware approximate candidate path and FP32 verification to be implemented before reporting precision/recall against this reference.
