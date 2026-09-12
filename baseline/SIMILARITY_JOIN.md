# Similarity join experiment protocol

> Historical exploratory protocol. As of 2026-09-12, new performance runs require explicit user confirmation. The active scope is Ours/CAGRA/GGNN with separately reported build time and search QPS–Recall. See [ANNS_PROTOCOL_REVIEW.md](ANNS_PROTOCOL_REVIEW.md). Commands below document the previous pilot, not authorization to resume it.

This first experiment implements **directed approximate kNN self-join** on the
normalized base vectors of SIFT and Text2Image. Every base vector queries the
same base dataset; each row produces k=10 distinct other IDs. Neither symmetric
edge closure nor connected components are part of the output.

Text2Image base→base is not the previous cross-modal OOD workload. Preserve
query.public.100K→base as a separate cross-join experiment when studying OOD.
The original external-query ground-truth files cannot evaluate self-join.

## Baseline choices

| Method | Measured computation | Role |
|---|---|---|
| cuVS CAGRA | Build navigation index, then query every base vector | Primary requested baseline |
| cuVS NN-Descent | Build approximate kNN graph, retrieve and select 10 neighbors | Direct graph-construction baseline |
| GGNN | Build hierarchical navigation graph, then query every base vector | Independent graph-search QPS baseline |
| cuVS IVF-Flat | Build IVF index, query every base vector | Integrated baseline linking back to existing experiments |
| cuVS brute-force | Exact full self-join on 100k base vectors | Exact control |
| Ours | Fresh anisotropic clustering, quantization, layout, then all-base CUDA search | Existing core adapted to self-join |

CAGRA's pruned navigation edges are not its nearest-neighbor query results.
Its index.graph must not be compared to our top-k output. NN-Descent's output is
a kNN candidate graph and is evaluated directly after exact scoring of its
returned candidates. This finalization and host graph retrieval are timed.
See [cuVS CAGRA](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra)
and [cuVS NN-Descent](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/nn-descent).

The initial CAGRA builder is `nn_descent` (20 iterations). Degrees 32/64 and
intermediate degrees 64/128 are tested for both methods. This is a bounded pilot,
not an exhaustive tuning of CAGRA. Its IVF-PQ and iterative-CAGRA builders remain
available through `--cagra-build` for subsequent experiments.

[GGNN](https://github.com/cgtuebingen/ggnn) provides CUDA/C++ and Python bindings;
its current build asks for CUDA 12+, a C++20 compiler and CMake dependencies.
[Tagore](https://github.com/ZJU-DAILY/Tagore) exposes `GNN_descent` for kNN graph
initialization plus separate pruning/index construction; it remains a follow-up
candidate. GGNN is added through a separate runner to meet the requested
multi-method graph-search QPS–Recall acceptance criterion. The integrated cuVS
NN-Descent API already cites the GPU NN-Descent work associated with GNND, so
counting GNND and the cuVS implementation as wholly independent algorithmic
families would need justification.

The diagram's RT-core label for CLOVER needs correction: the
[CLOVER paper](https://sean-chester.github.io/assets/preprints/ics-kamel-2025.pdf)
describes an exact spatial method optimized for 3D, evaluated on V100, and
compares against RT-core approaches. We do not prioritize it for the current
128/200-dimensional task; lack of RT cores on V100 is not the reason.

## Timing and quality

- A single visible V100 is used; no multi-GPU aggregation. `CUDA_VISIBLE_DEVICES`
  is chosen before Python starts and recorded in each result.
- Identical FP32 normalized inputs are verified by a SHA-256 digest across the
  TCR and cuVS environments. Exact ground truth uses FP32 PyTorch inner products
  with TF32 disabled. cuVS searches squared L2 on the same unit vectors; our
  kernel estimates inner products. They represent the same cosine ordering up
  to floating-point/tie differences.
- The main suite's quality evaluation samples 2,048 base rows uniformly without
  replacement, seed=100, and searches the entire selected base exactly. Recall
  is sampled, not an exhaustive recall measurement of all graph edges.
- Strict ID recall is primary. A separate distance-based statistic accepts
  inner products within 2e-6 of the exact kth score, to expose near-tie effects;
  do not replace strict recall with this statistic without saying so.
- Each configuration's final repeated graph is checked in full for out-of-range IDs, self edges,
  duplicate neighbors and shape. Identical vectors with different IDs remain
  legitimate neighbors. Search indices request k+1 results; our kernel has a
  matching k=11 specialization. A CuPy kernel handles cuVS output filtering and
  selection without adding a long sequence of tiny Python/GPU operations.
- `build_s` measures a fresh index build once. Ours includes clustering,
  random rotation creation, quantization and reordering; old `.pt` caches are
  not reused. cuVS initialization/context cost is partly in backend setup;
  recorded first-build numbers are not repeated build medians.
- `join_s` is the median of 3 complete all-N passes after warm-up, including
  query preparation, search, self removal/selection and an int32 Nxk graph in
  CPU memory. NN-Descent's join phase is extraction/finalization, not query-time
  graph search. The full graph is materialized even when not saved to disk.
- Recall is evaluated on the final repeat's graph; timing uses the median of
  three repeats. Recall standard error is over the sampled queries, not a
  confidence interval over independent index builds.
- `build_plus_join_s = build_s + join_s` represents one build plus one full
  self-join, not the cumulative cost of a parameter sweep. Exact GT, validation,
  input IO/normalization/initial transfer, Python imports/JIT compilation, and
  disk serialization of the graph are outside this scope. IO, normalization
  and backend setup are recorded separately. Thus the main total starts from
  a normalized resident base, not from raw files on disk.
- Build counts, search repeats, parameters, package versions, source hashes
  and base hash are stored. The working source hash matters because experiments
  can precede the final Git commit. No claim about peak GPU memory is made.

## Running

From `/home/lwx`, run the complete pilot sequentially on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 bash baseline/run_similarity_join_suite.sh 100000 1000000
```

The launcher selects TCR for our method/GT preparation and cuvs_env for cuVS
methods. It sets the environment library directory to resolve libstdc++
correctly; without that setting this machine's system library lacks the
`CXXABI_1.3.15` needed by the installed RMM. It also sets CUDA_HOME for compiling
the existing inline extension against the environment toolkit.

The pilot uses the first 100k or all 1M base vectors, clusters=512 or 2000,
max k-means iterations=100, and batch=1000/10000. Batch changes do not change
which queries are measured: all selected base rows are always queried.

To run a standalone configuration, first prepare a GT file with the exact same
dataset/limit/k and then use it in the desired backend:

```bash
bash baseline/run_similarity_join.sh --dataset SIFT/sift_base.fbin --limit 100000 --prepare-only --gt .cache/similarity_join/SIFT_100000_k10_gt.npz --eval-queries 2048
bash baseline/run_similarity_join.sh --dataset SIFT/sift_base.fbin --limit 100000 --algorithm cagra --gt .cache/similarity_join/SIFT_100000_k10_gt.npz --output V100/similarity_join/cagra_custom.json --cagra-build nn_descent --search-grid 32 64 128 256
```

The suite preserves completed result files and refuses to skip incomplete
results. To change parameters, use new output paths; do not silently overwrite
results. Optional `--save-graph .cache/similarity_join/graph.npy` saves the LAST
configuration's graph. Large graph/GT files remain outside Git.

```bash
/home/lwx/.conda/envs/TCR/bin/python baseline/test_similarity_join.py
/home/lwx/.conda/envs/TCR/bin/python draw/draw_similarity_join.py --batch 10000
```

## GGNN and acceptance figures

GGNN is built from author commit `2d03b36362bc824e37099092eabb95172ec18b64`
in `.cache/similarity_join/ggnn-src`, with the Python package installed under
`.cache/similarity_join/ggnn-python` (neither is committed). Compilation uses
TCR's CUDA 12.4, GCC 12.2, `TORCH_CUDA_ARCH_LIST=7.0`, and TCR/lib in
`LD_LIBRARY_PATH`. Two **build configuration only** changes in pyproject.toml
are needed: replace `build_args = ["-j"]` by `["-j4"]`, and add
`CMAKE_POLICY_VERSION_MINIMUM = "3.5"` under
`[tool.py-build-cmake.cmake.options]` for gflags compatibility with CMake 4.
No GGNN algorithm code is changed. Install with TCR's `python -m pip install
--no-deps --target .cache/similarity_join/ggnn-python .cache/similarity_join/ggnn-src`
and the above environment variables, including PATH/CUDACXX selecting TCR's nvcc.
This is the author's current 0.9.0 Python package (CMake project version 0.9.1),
not the older `release_0.5` code corresponding to the original paper.

The runner uses normalized FP32 vectors on GPU, Euclidean distance, k_build=32,
tau_build=0.5, two refinement iterations, and max query iterations=400.
Search tau is swept over 0.2/0.4/0.6/0.8/1.0/1.5/2.0. It requests 11 neighbors,
removes self and outputs 10; validation rejects duplicate or invalid output.
All data/GT and evaluation utilities are shared with the cuVS/Ours runner.
Per-batch verbose logging is disabled with `set_log_level(-1)` and
`GLOG_minloglevel=1`. The benchmark includes Python binding/adapter overhead;
it is an application search-pipeline measurement, not a CUDA-event kernel microbenchmark.

After the initial suite, run these **sequentially on the same GPU**:

```bash
bash baseline/run_ggnn_join_suite.sh 100000 1000000
/home/lwx/.conda/envs/TCR/bin/python draw/draw_similarity_join.py --batch 1000
/home/lwx/.conda/envs/TCR/bin/python draw/draw_similarity_join.py --batch 10000
/home/lwx/.conda/envs/TCR/bin/python draw/draw_graph_qps.py --size 100000
/home/lwx/.conda/envs/TCR/bin/python draw/draw_graph_qps.py --size 1000000
/home/lwx/.conda/envs/TCR/bin/python baseline/check_similarity_join_results.py
```

`GRAPH_QPS_RECALL_{size}.png/.pdf` are the acceptance figures: rows=SIFT/T2I,
columns=batch1000/10000, curves=Ours/CAGRA degree32/64/GGNN. They show full
search-pipeline QPS including host output, excluding build. Recall is sampled,
and the figures use the complete measured curves, not only Pareto envelopes.
Per-dataset `comparison_batch*.png/.pdf` additionally show end-to-end graph
generation throughput and time, including NN-Descent and other controls.
NN-Descent is excluded from query QPS because its graph is already built.
The result audit requires all 30 main JSON files and 220 operating points,
checks batch/GT/data agreement and time/rate arithmetic, and writes
`V100/similarity_join/VALIDATION.json`. GPU kernel edge-case checks are in
`baseline/test_similarity_join_gpu.py` (run using cuvs_env and its library path).

## Relation to semantic deduplication

A kNN self-join is a useful primitive, but a fixed k cannot enumerate every
threshold-similar pair in a dense duplicate cluster. Semantic deduplication also
needs a threshold, candidate completeness criteria, and a representative/removal
policy. NeMo Curator performs clustering, within-cluster pairwise similarity and
duplicate identification; its output is not simply a kNN graph. A comparison
must match the retention policy and evaluate duplicate-pair/decision recall as
well as time. Cross-dataset leakage checking is an existence/threshold query,
not necessarily all-pairs enumeration. NeMo is planned but not run in this task.
See [NeMo semantic deduplication](https://docs.nvidia.com/nemo/curator/curate-text/process-data/deduplication/semdedup).
