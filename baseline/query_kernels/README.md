# Experimental RaBitQ scan kernels

The production default remains `reference`. Only k=10 fused search is supported by these experimental variants. Search budgets, index, FP16 inputs / FP32 WMMA accumulation, correction formula, candidate order within each cluster and final top-k are retained.

| `RABITQ_QUERY_BACKEND` | Query task split | D tile | LAION shared memory/block |
|---|---|---|---|
| `reference` | No | Full | 84 KiB |
| `scan_split` | 64 queries/block-task | Full | 84 KiB |
| `scan_d128` | No | 128 | 24 KiB |
| `scan_split_d128` | 64 queries/block-task | 128 | 24 KiB |

Set the environment variable once for the benchmark process. For the currently validated LAION workload, use `scan_split_d128` for batch=1000, and `scan_split` for batch=10000 (complete 44-budget regression passed). SIFT/T2I performance evaluation is awaiting user confirmation. Other dimensions have synthetic correctness coverage, not performance acceptance.

```bash
RABITQ_QUERY_BACKEND=scan_split_d128 <existing query command>
```

Compile `baseline.query_kernels.optimized.extension()` during process/index initialization, outside steady-state query timing; report compilation separately. Query-dependent prefix sums and task allocation stay inside the timed search. There is no new static index metadata cache in this stage.

`integration_copy.py` preserves reference routing and dispatches only the fused scan call. `ops.cu` uses the current PyTorch device and stream. GPU task expansion builds a compact list; the launch bound is `floor(query_cluster_pairs/64) + active_clusters`. Extra blocks return before accessing uninitialized task entries. Empty clusters and missing local candidates keep the original initialized sentinel outputs.

Validation / benchmarks:

```bash
CUDA_VISIBLE_DEVICES=0 bash baseline/run_query_tiles.sh test
CUDA_VISIBLE_DEVICES=0 bash baseline/run_query_tiles.sh memcheck
CUDA_VISIBLE_DEVICES=0 bash baseline/run_query_tiles.sh benchmark
CUDA_VISIBLE_DEVICES=0 bash baseline/run_query_tiles.sh large-batch
```

Benchmark outputs refuse to overwrite existing `LAION.json` / `LAION_B10000_SPLIT.json`. For a new formal run, choose a new output directory in the runner and obtain protocol confirmation for changed parameters. Current artifacts are in `V100/query_optimization/20261008_scan/`; build preparation is not a three-build benchmark. The original 20261008 profile and all historical QPS figures are retained.

## Round 2 (340 correctness cases and memcheck passed; performance pending)

`tiles.py` / `tiles_v2.cu` expose `scan_q16`, `scan_q32`, `scan_q64`, and
`_d128` variants. Original `ops.cu` and its backend names remain unchanged.
`profile=True` returns block-cycle counters in a separate third tensor; those
instrumented results must not be used for performance curves.

Optional `query_context=QueryIndexContext(assignments, original_ids, clusters)`
can be passed through the query pipeline. Build it explicitly after building or
loading the index, synchronize and report preparation time/bytes separately.
Recreate it after changing the index; external CUDA writes are not detected by
PyTorch version counters and require explicit recreation. It caches no queries.

Round 2 waits for an idle card, then launches **one process at a time**.
Correctness and memcheck can be reused from the hash-verified shared-GPU
validation manifest. Formal performance runs are LAION, then SIFT; both datasets
are never resident together. Shared-GPU validation contains no throughput claim.

```bash
bash baseline/run_query_round2.sh --output-dir V100/query_optimization/20261009_tiles
```

Check `QUEUE.json` before starting another run. If a test fails or another GPU
process interferes, the queue stops with logs intact; do not overwrite results.
