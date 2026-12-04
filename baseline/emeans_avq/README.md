# E-means → residual PQ/AVQ → cluster-centric GPU query

An isolated SIFT experiment. Existing `scann_indexing.py`, `gemini_quantize.py`, `integration_copy.py`, and production query kernels are unchanged by this task.

## What is implemented

1. `partition.py` calls the existing official E-means FP32 tensor implementation. Five epochs train ordinary L2 centers; final reassignment produces one IVF list per vector.
2. `codec.py::train_codebooks` trains 64 shared two-dimensional residual codebooks, each with 256 words. Codewords are frozen in FP16. This is standard residual product quantization.
3. `cuda_codec.py` / `encode.cu::encode_rows` create one uint8 word ID per subspace. Ordinary PQ minimizes each subspace's reconstruction error. AVQ starts with PQ, then adjusts code IDs under the noise-shaped objective below. The codebook stays fixed; there is no D×D center solve here.
4. `query.py` reconstructs codeword vectors plus coarse centers directly into shared memory. The existing FP16 cluster-centric WMMA and fused local top-10 structure is reused through a checked, generated source derivative. The generated source lives in `.cache/emeans_avq/kernel/`; the base file is never edited.

For original normalized x, stored coarse center c, residual r=x−c, product reconstruction r_hat, and u=x/||x||:

    e = r - r_hat
    loss = ||e||² + (eta - 1) (e·u)²
    eta = (D - 1) threshold² / (||x||² - threshold²)

The CUDA encoder maps one vector to one 256-thread block. Each thread evaluates one replacement codeword; a block reduction selects the best permissible replacement. It initializes every subspace with ordinary PQ, orders subspaces by initial error, performs at most 10 coordinate sweeps and stops if no IDs change. Only strict objective improvements with non-increasing parallel-error square are accepted, following the official ScaNN policy. FP64 is used for these statistics; output IDs remain uint8.

The query decoder uses uint8 IDs to fetch **two FP16 codeword coordinates**. It adds the stored coarse center and writes FP16 candidates into shared memory. Multiple queries share this tile. WMMA multiplies FP16 query and reconstructed candidate tiles, accumulates in FP32, then keeps local top-10. Global top-10 merges the selected IVF lists. There is no full N×D decoding in the compressed path and no original-vector refinement.

## Controls and interpretation

- Same E-means partition, same query router and q32/128-thread scan geometry for FP16/PQ/AVQ.
- Same trained FP16 codebook for PQ and AVQ: this directly tests AVQ's codeword selection.
- Predecoded AVQ retains the same reconstructed values but stores full FP16 vectors: its difference isolates decoding cost.
- SIFT D128: raw FP16 payload256 bytes/vector, product-code payload64 bytes/vector, plus shared codebooks/centers and IDs. This experiment uses4 bits/dimension; previous RaBitQ used8 bits/dimension. Old experiments use another partition and remain separate.
- The primary evidence is measured QPS–Recall, preparation cost and storage. Lower training loss is supporting evidence; it does not guarantee better ANN quality.
- See [PROTOCOL.md](PROTOCOL.md) for all fixed parameters, timing and memory boundaries. No T2I/LAION authorization is inferred from this SIFT run.

## Entry points

Environment: `/home/lwx/.conda/envs/TCR`, V100 SM70. Choose an idle GPU before launching.

```bash
PATH=/home/lwx/.conda/envs/TCR/bin:$PATH CUDA_VISIBLE_DEVICES=4 \
  CUDA_HOME=/home/lwx/.conda/envs/TCR TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 \
  /home/lwx/.conda/envs/TCR/bin/python -m baseline.emeans_avq.validate --device cuda --emeans

# First launch only; refuses to overwrite an existing suite.
/home/lwx/.conda/envs/TCR/bin/python -m baseline.emeans_avq.launch --gpu 4

# After all three builds and the query job finish:
/home/lwx/.conda/envs/TCR/bin/python -m baseline.emeans_avq.summarize
```

The detached suite records state in `V100/emeans_avq/20261204_sift_v1/PROGRESS.json`, includes a GPU coexistence check, and stops its own worker on a foreign GPU job. Model caches are saved to `.cache/emeans_avq/20261204_sift_v1/` and are excluded from Git. Do not resume by overwriting partial artifacts: archive the failed attempt and document the reason first.

## Completed SIFT result

Three fresh preparations and 200 query points are archived in [REPORT.md](../../V100/emeans_avq/20261204_sift_v1/REPORT.md); detailed Chinese interpretation is in [INTERPRETATION.md](../../V100/emeans_avq/20261204_sift_v1/INTERPRETATION.md). AVQ improves maximum-budget Recall by about13 percentage points over same-codebook PQ, but this 4-bit/dimension configuration reaches only about0.878 without refinement. Packed decoding is slower than the FP16 control; compression reduces current index storage by73.39%. The existing production route remains in place.

The report also requires the untimed full-index oracle. After the query job, use the same CUDA environment as above to run `python -m baseline.emeans_avq.audit_full`, then run the CPU-only summarizer. `SOURCE_LOCK.json` retains the exact formal-run hashes; `POSTRUN_MAINTENANCE.json` explains subsequent JIT-cache/provenance/report maintenance. E-means comes from an official Faiss source archive; its commit and verified source files are recorded in `EMEANS_PROVENANCE.json`.
