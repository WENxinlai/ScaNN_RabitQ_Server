# Experimental RaBitQ scan kernels

The production default remains `reference`. Only k=10 fused search is supported by these experimental variants. Search budgets, index, FP16 inputs / FP32 WMMA accumulation, correction formula, candidate order within each cluster and final top-k are retained.

| `RABITQ_QUERY_BACKEND` | Query task split | D tile | LAION shared memory/block |
|---|---|---|---|
| `reference` | No | Full | 84 KiB |
| `scan_split` | 64 queries/block-task | Full | 84 KiB |
| `scan_d128` | No | 128 | 24 KiB |
| `scan_split_d128` | 64 queries/block-task | 128 | 24 KiB |

Set the environment variable once for the benchmark process. The first round validated LAION `scan_split_d128` for batch=1000 and `scan_split` for batch=10000 (44 budgets each). Round-2 selections are below. T2I has no new performance measurements; other dimensions have synthetic correctness coverage only.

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

## Round 2 (completed 2026-10-10)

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


The completed run used GPU2 sequentially for LAION and SIFT, then a separate
SIFT small-batch fallback. Final fixed configurations (all historical budgets):

| Dataset | Batch | Backend | Explicit context | Median QPS / reference |
|---|---:|---|---|---:|
| LAION | 1000 | `scan_q32_d128` | Yes | 1.534x |
| LAION | 10000 | `scan_split` | No | 1.251x |
| SIFT | 1000 | `scan_split` | Yes | 1.203x |
| SIFT | 10000 | `scan_split` | Yes | 1.332x |

All selected points have identical final IDs/scores/Recall and higher QPS than
their paired original. SIFT's initial tile16 + context regressed at high budgets;
its full raw results remain in `SIFT.json`, while the entire accepted small-batch
curve comes from `SIFT_B1000_FALLBACK.json`. No per-budget backend switching.
LAION batch1000 improves a further 10% median over round1, with one high-budget
point 0.7% lower; batch10000 retains round1. Production default is still reference.
Context costs about 3.838 MiB and 0.54–0.61 ms preparation, counted at build/load.
See `V100/query_optimization/20261009_tiles/REPORT.md` and `VALIDATION.json`.

```bash
python3 baseline/validate_query_round2.py --results /home/lwx/V100/query_optimization/20261009_tiles
/home/lwx/.conda/envs/TCR/bin/python draw/draw_query_round2.py --results /home/lwx/V100/query_optimization/20261009_tiles
```


## Round 3: fixed top-10 insertion and packed loads

`selection_v3.cu` is a separate fork of v2. `scan_v3_q{32,64}[_d128]_{insert,load,both}`
exposes independent insertion/load switches, without changing prior backends.
The insertion loop expands ten static positions from last to first with strict
`>` comparisons, preserving traversal priority for equal scores. Packed loads
read four uint8 codes or two half query elements per word. Use the project's
CUDA-allocated tensors with 4-byte aligned starting addresses; arbitrary
misaligned storage-offset views are outside this experimental backend's input
contract. Dimensions remain positive multiples of 16, at most 512.

905 correctness cases cover D=32/128/144/256/512, query/candidate tails, empty
clusters, exact/mixed ties, profile outputs, current streams and explicit context;
Compute Sanitizer memcheck reports zero errors. See
`V100/query_optimization/20261010_selection/`. Million-scale validation uses the
confirmed round-2 per-batch tile/context configuration and compares each switch
separately before a fixed winner is replayed over all historical budgets.
No baseline is newly measured, and the production default remains `reference`.

```bash
# Existing output refuses overwrite; check QUEUE.json before attempting a run.
bash baseline/run_query_round3.sh 6
# After the sequential queue completes:
/home/lwx/.conda/envs/TCR/bin/python draw/draw_query_round3.py --results /home/lwx/V100/query_optimization/20261010_selection
python3 baseline/validate_query_round3.py --results /home/lwx/V100/query_optimization/20261010_selection
```


Round-3 formal validation is complete. Use `scan_v3_q32_d128_both` + context for
LAION batch1000, `scan_v3_q64_both` without context for LAION batch10000, and
`scan_v3_q64_both` + context for both SIFT batches. All 44/25 historical budgets
per batch match the original IDs/scores/Recall exactly and outperform paired
round2. Median QPS gains over round2: LAION 57.9%/20.5%, SIFT 42.1%/47.2%.
The default remains `reference`; set the backend explicitly and pass the prepared
context for the configurations that use it. All timing groups, including reverse
order rechecks, are retained. This does not claim overall superiority to CAGRA;
see the measured threshold comparisons and historical-baseline caveat in REPORT.

## Round 4: persistent shared queries and cooperative scoring

`reuse_v4.cu` adds `scan_v4_q{32,64}[_d128]_{reuse,score,both}`.
Only `score` is exposed for full-D; full-D already loads a query tile once.
D128 `reuse` loads all query dimensions once and keeps the tile in shared memory
across candidate blocks. The last dimension-block barrier is omitted because
result stores use separate shared addresses and the following block barrier
protects all next-iteration writes. The q32/D512 configuration uses 38 KiB
shared memory, versus 14 KiB in v3; reduced occupancy may offset fewer loads.
`score` distributes 16 candidate scores per query across the 128 threads, then
uses v3's fixed insertion in original candidate order. It introduces one barrier
and shared-memory writeback per candidate block. No precision, candidate, or
traversal changes are allowed. Both packed inputs require 4-byte alignment.

The production default and v1/v2/v3 implementations remain intact. Round-4
results and confirmed protocol are in `V100/query_optimization/20261010_reuse/`.
Validation uses 605 boundary/tie/stream/context cases, full memcheck, and
98-case racecheck/synccheck subsets before sequential LAION/SIFT measurements.
Use `QUEUE.json`/`REPORT.md` for actual completion, not this command list.

```bash
# Refuses to overwrite existing measurements; uses one GPU, sequential processes.
bash baseline/run_query_round4.sh 6
/home/lwx/.conda/envs/TCR/bin/python draw/draw_query_round4.py --results /home/lwx/V100/query_optimization/20261010_reuse
python3 baseline/validate_query_round4.py --results /home/lwx/V100/query_optimization/20261010_reuse
```


Round-4 validation is complete and **none of the v4 candidates is accepted**.
Shared reuse in LAION1000 is about 15.6% slower; cooperative scoring is about
3.5% slower in both LAION batches and 4.2%/9.1% slower in SIFT1000/10000
(geometric mean of paired diagnostic QPS ratios, retaining reverse rechecks).
Keep the round-3 per-batch configuration above. The new plots use its round-4
full-budget remeasurement; gains over the original belong to rounds 1–3.
All tested outputs match exactly and safety checks pass. Shared occupancy and
extra scoring barriers/writebacks are plausible costs, not hardware-counter
attribution. See the plan's section 12 for untested warp-local and D256 ideas.


## Round 5: warp-owned selection and D256

`warp_v5.cu` assigns each WMMA warp's 16 query rows to its lanes 0..15 for
scoring, stable top-10 insertion, and output. Result-store synchronization is
warp-local; all cross-warp barriers protecting candidate/query tile reuse remain.
Candidates, tie ordering, score expression and ascending 16-dimensional WMMA
accumulation are unchanged. Independent D256 variants keep the original
ownership for ablation. Backends: `scan_v5_q{32,64}[_d128]_warp`, and
`scan_v5_q{32,64}_d256_{base,warp}`. No earlier backend or default is replaced.

Confirmed protocol and actual completion status are in
`V100/query_optimization/20261010_warp/`. Safety coverage adds D272 for partial
D256 tails: 726 correctness/memcheck cases and 147 racecheck/synccheck cases.
Formal evaluation is LAION then SIFT, never simultaneous on one GPU.

```bash
bash baseline/run_query_round5.sh 6
/home/lwx/.conda/envs/TCR/bin/python draw/draw_query_round5.py --results /home/lwx/V100/query_optimization/20261010_warp
python3 baseline/validate_query_round5.py --results /home/lwx/V100/query_optimization/20261010_warp
```


Round 5 is complete. **Accept `scan_v5_q64_warp` only for LAION batch10000**,
without context: 0.14–2.11% improvement over paired v3 across all 44 budgets,
median 1.71%. Keep v3 for LAION1000 and both SIFT batches. LAION1000/SIFT1000
warp candidates have 4/6 regressing full-budget points; SIFT10000 fails the
three-budget gate. D256 and combined variants lose in LAION ablations.
Default remains reference; no per-budget backend switching. All tested outputs
are exact, all CUDA safety checks pass, and full raw negative results remain.
The new plots compare the final per-batch configuration against the original;
most cumulative gains come from earlier rounds, and other baselines are historical.

## Round 6: 16D-major shared layout (experimental)

`scan_v6_q32_layout`, `scan_v6_q64_layout` store query/candidate tiles in
16-dimensional-major shared layout. The corresponding `_alias` variants reuse
candidate scratch for WMMA output after a cross-warp barrier. Full-D only,
`k=10`, padded dimensions divisible by16 and at most512; packed-load alignment
requirements match v5. Query values, candidate traversal, ascending16D WMMA
accumulation, scoring, stable insertion, and final GPU merge stay unchanged.

For D512, q32 shared usage is50KiB (layout) or48KiB (alias), q64 is84/80KiB.
The smaller q32 scratch can fit two blocks in96KiB shared memory, subject to
hardware allocation; this is a resource bound, not a measured speedup. Alias
requires the extra barrier before result writes and the existing end-of-candidate
barrier before scratch reuse. The default remains `reference`; no dataset-name
routing is introduced. Validation and approved LAION large-batch results live in
`V100/query_optimization/20261011_layout/`.

## Accepted configurations after round 13

These are explicit experimental settings; the production default still uses
`reference`. Select the backend with `RABITQ_QUERY_BACKEND`, and pass a
`QueryIndexContext` to `full_pipeline_search` where the table requires it.
Context preparation belongs to index build/load and must be recreated after
index mutation. Query-dependent preparation remains inside query timing.
For every workload in the table, also set `RABITQ_QUERY_ROUTING=histogram`.
The scan backend names stay as shown; the `_histogram` suffix in result files
is a combined label, not a backend name. Defaults remain reference for both
backend and routing; selection is explicit, with no dataset-name dispatch.

| Validated workload | Backend | Context |
|---|---|---|
| LAION 1M, batch1000 | `scan_v7_q32_prefetch` | yes |
| LAION 1M, batch10000 | `scan_v7_q32_prefetch` | no |
| SIFT 1M, batch1000 | `scan_v9_q32_t64` | yes |
| SIFT 1M, batch10000 | `scan_v8_q64_prefetch` | yes |
| T2I 1M, batch1000 | `scan_v6_q32_alias` | no |
| T2I 1M, batch10000 | `scan_v6_q32_alias` | no |

Round 7 replays all historical budgets on the same index, one dataset per
process, serially on GPU5. SIFT's median incremental speedups over paired v3
are 45.48% / 71.98%, with no regressing budget. LAION small-batch v6 has 14
regressing budgets and is not accepted; keep v3 for its entire curve. All tested
IDs, scores, and recall are identical. T2I was deferred in round 7 and resumed
by the user in round 8 below. No dataset-name dispatch or per-budget
backend switching is introduced.

Results: `V100/query_optimization/20261011_transfer/REPORT.md` and
`VALIDATION.json`. The `run_query_round7.sh` runner refuses to overwrite these
archived results. Repeating a performance run needs a new explicit output path.

Round 8 is complete: T2I 1M, both batches, same fixed index and all 25 historical
budgets each. Accept `scan_v6_q32_alias` without context for both. Median QPS
is 2.207x / 2.721x the paired original, with no regressing point and identical
IDs/scores/recall. Relative to the v5 q64 control, median ratios are 1.668x /
1.685x; T2I had no previously accepted v5 backend. The unchanged CUDA reuses
round-6 SHA-verified safety evidence, including D256, and checks exact outputs
on all real-data measurements. Artifacts and audit:
`V100/query_optimization/20261011_t2i/REPORT.md` and `VALIDATION.json`.


## Round 9: register-prefetch (completed 2026-10-11)

Accept `scan_v7_q32_prefetch` for LAION 1M/batch10000 only. This opt-in
D512/Q32/k10 kernel keeps v6's 48 KiB shared layout and preloads the next
16-candidate tile into registers. D512 specialization and fixed loop unrolling
are part of the tested implementation; their separate contribution has not
been isolated. Production registers rise from 72 to 125, stack/local remain 0.
The original and all historical CUDA sources are unchanged; default reference
and other scene selections remain available. Unsupported dimensions are rejected.

All 44 historical budgets are 40.35%–46.46% faster than paired v6 (median
44.99%), with identical IDs/scores/recall and no regressions. Safety checks:
16 correctness/memcheck cases, 7 focus racecheck/synccheck cases, zero errors.
The former count includes one common context check; the rest exercise scan
boundaries, profiling outputs, exact ties and non-default streams.

Artifacts: `V100/query_optimization/20261011_prefetch/REPORT.md` and
`VALIDATION.json`. CAGRA comparisons remain historical; no claim of uniform
same-recall superiority or a new recall ceiling. LAION small-batch and other
dimensions have not been performance-validated with this backend.


## Round 10: prefetch transfer (completed 2026-10-11)

On one V100, serial independent processes and fixed P0 indices, accept v7 q32
with context for LAION batch1000: all 44 budgets improve over paired v3,
median +62.11% (range +40.54% to +73.44%). This includes the full path change
from v3 D128 to v7 D512; it is not an isolated prefetch attribution.

New `prefetch_v8.cu` specializes register prefetch for D128. Four uint32 values
per thread cover a 16-candidate tile; Q32/Q64 keep 12/20 KiB dynamic shared
memory. Both compile with 96 registers and zero stack/local storage. Accept
q32 for SIFT batch1000 and q64 for batch10000, both with context: median
incremental +5.28% / +11.18%, all 25 budgets improve. SIFT large-batch q32
loses the diagnostic comparison and is not selected. IDs/scores/recall are
identical in every measured configuration. No per-budget backend switching.

Safety: 47 boundary/tie/stream/context cases and memcheck, 20 focus
racecheck/synccheck cases, 6 actual context-dispatch cases and memcheck.
No errors. Sources and input/GT/index hashes, timing arithmetic, all budget
coverage and serial GPU use are audited in `20261011_prefetch_transfer/VALIDATION.json`.
Results live under `V100/query_optimization/20261011_prefetch_transfer/`.
Original/default and all earlier backends remain available. T2I selections
remain round 8; LAION large-batch remains round 9, with no context. CAGRA
is historical in the updated figures and has not been rerun this round.


## Round 11: two-warp SIFT small-batch scan (completed 2026-10-11)

Accept `scan_v9_q32_t64` with context for SIFT 1M/batch1000 only.
The independent D128/Q32/k10 backend uses 64 threads instead of 128;
each thread prefetches eight uint32 words, keeping shared memory at 12 KiB,
ascending accumulation and stable top-10 insertion unchanged. Production
registers are 124 (v8:96), diagnostic registers 129, stack/local both zero.
No new hardware-counter claim is made for v9.

All 25 historical budgets improve over paired v8: median +7.12%, range
+2.71% to +12.00%, identical IDs/scores/recall. No per-budget switching.
Safety checks: 16 boundary/tie/stream tests and memcheck, 7 focus race/sync
checks, 2 context-dispatch tests and memcheck, all pass. Current evidence:
`V100/query_optimization/20261011_sift_twowarp/REPORT.md` and `VALIDATION.json`.

A source review corrected a profile-only counter-output loop before final
acceptance. The first source and results are retained separately as superseded;
all safety checks and performance were rerun after correction. Only corrected
results supply current plots. Other workloads retain their prior settings,
and reference stays the default. Next investigation: task routing fusion.


## Round 12: GPU task routing (completed 2026-10-11)

Accept histogram routing with v9/context for SIFT 1M/batch1000. Three CUDA
kernels count cluster tasks, compute their prefix sums, and scatter query IDs,
cluster ranks and coarse scores. All per-call allocations are timed. Empty
clusters have zero tiles. The existing scan sources remain byte-identical.
Atomic scatter may reorder different queries within a cluster; each query's
candidate order, score accumulation, ties and output slot remain unchanged.

The opt-in route supports 1..2048 clusters, contiguous CUDA int32 IDs and
float32 scores, k10. Defaults preserve the reference route and backend.
Safety: 28 routing/integration cases and memcheck, 7 race/sync cases, all pass.
All 25 budgets preserve exact IDs/scores/recall and improve paired v9 QPS by
4.04%..34.50%, median 19.73%. Seventeen reverse checks retain all timing groups.
The cumulative median vs original is 3.348x. Other workloads are not validated
with histogram routing. See `20261011_sift_routing/REPORT.md` and `VALIDATION.json`.


## Round 13: routing transfer (completed 2026-10-11)

On GPU5, independent serial SIFT/LAION/T2I processes preserve fixed P0 indices,
accepted scan backends and context modes. Accept histogram routing for all five
new workloads, with exact IDs/scores/recall and no regressions over every
historical budget (25 per SIFT/T2I batch, 44 per LAION batch):

| Workload | Paired median QPS gain | Full-budget range |
|---|---:|---:|
| SIFT batch10000 | 4.73% | 2.40%–13.41% |
| LAION batch1000 | 4.41% | 0.97%–13.61% |
| LAION batch10000 | 1.23% | 0.80%–6.62% |
| T2I batch1000 | 7.08% | 1.80%–13.64% |
| T2I batch10000 | 2.26% | 1.47%–9.06% |

SIFT batch1000 retains round12. No scan or routing source changed; 63 transfer
correctness/memcheck cases and 17 race/sync cases pass. All dynamic allocations
remain in query timing. There are 45 diagnostic and 489 full-grid records,
with three reverse rechecks merged without discarding samples. Original CUDA,
GT/index/source hashes and plot provenance pass validation. This round does
not repeat fresh builds, baseline timing or hardware counters. Small measured
gains do not imply a hardware-independent guarantee. Complete results and
three PNG figures: `V100/query_optimization/20261011_routing_transfer/`.
