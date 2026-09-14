# LAION independent-query ANNS — confirmed 2026-09-14

User explicitly confirmed the proposed workload and extended budgets before GPU work. Scope: Ours, cuVS CAGRA, GGNN; one V100, sequential processes; build and search reported separately. No self-join results enter this comparison.

## Data and provenance

Base is `LAION/img_emb_0.npy[:1000000]`, query is `LAION/text_emb_0.npy[:10000]`; both source files are 1000448×512 FP16. Batch 1000/10000 selects the corresponding query prefix. The local historical loader `baseline/FaissIVFPQ.py` uses this direction, but no download manifest, embedding generator, pairing metadata or original GT generator was found. Same-row image/text pairing is **unverified**. Do not remove an image solely because its ID equals the query row number. Cross-modal pairing would not itself constitute self-query.

Original `knn_ground_truth0.npy` is 10000×100 int64, IDs 0–999998, no duplicate neighbors, 7889 rows include same-numbered IDs. These observations do not establish the GT base range, metric, direction or all exclusions. `small_ground_truth_test.gt` is actually NPY, 500×40 int32, maximum 407274773, not the legacy GT prefix; excluded from evaluation.

Selected base/query had zero nonfinite elements and zero zero-norm rows in the initial CPU audit. Preparation rechecks, converts to FP32, row-normalizes, records complete source-file, selected FP32 and normalized-array SHA256. Preserved normalized arrays and GT are in ignored `.cache/anns_confirmed/LAION/<run>/`; no source modification or index-cache reuse.

GT is exhaustive normalized FP32 IP top10, TF32 disabled, query tiles128/base tiles65536. Merging tile top10 is exact up to floating-point comparisons/ties. Uniformly spaced32 query rows are checked against FP64 exhaustive search. Mismatches stop formal evaluation for numerical review; no silent deletion. New/legacy top10 set agreement is diagnostic only. Recall is mean intersection size/10 over **all B queries**; illegal/duplicate IDs fail validation.

## Build and query timing

Every method builds three independent indexes from the same normalized GPU-resident base. Report each wall-clock measurement, mean and sample standard deviation. Ours: partition, quantization, layout separately. Input IO/normalization/initial H2D/import/JIT excluded; index allocations during build included. Input and ordinary runtime allocator state persist; these are not three cold-process starts. Query uses the last built index for both batches and all budgets.

Each query setting: two warmups, three groups of three calls; CUDA synchronization at group boundaries; arithmetic mean latency and QPS=B/mean. Ours reuses `benchmark_qps_recall_cuda_manual`, adding measured query half/padding/rotation mean to full coarse-search/bias/search/GPU-top10 pipeline mean. Its diagnostic qps_gpu is not plotted. A callback saves each point and allows adaptive budgets without rebuilding or remeasuring preprocessing. Graph methods measure full official GPU-result API calls, including normal output allocation and internal synchronization. D2H/Recall excluded. Group CV>20% is reported, not filtered.

CAGRA uses sqeuclidean, GGNN Euclidean, Ours quantized inner product. Unit-normalized FP32 inputs share a cosine ranking target, subject to numerical rounding.

## Parameters

Build: Ours clusters2000/max_iters100/T0.1/seed100, RaBitQ8/floor/128 t candidates/chunk1000; CAGRA graph32/intermediate64/NN-Descent20; GGNN k_build32/tau_build0.5/refinement2. Search never changes these. A different graph degree or cluster count would require a separate index record.

Initial budgets:

- Ours top_c: 8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,768,1024.
- CAGRA itopk32/64/128/256 × iterations1/2/4/8/16/32/64/128/auto; min_iterations0, width1, then width2/4 near threshold candidates. Auto is API value0. SearchParams are round-trip checked; runtime actual iteration count is not exposed.
- GGNN tau0.6 × iterations8/16/32/64/128/256/400/1000/2000; iterations400 × tau0/0.01/0.025/0.05/0.1/0.2/0.4/0.8/1/1.5/2.

Confirmed extensions on the **same index**:

- Ours below0.99: top_c1280/1536/1792/2000; if initial minimum exceeds0.85: top_c1/2/4/6.
- CAGRA if target neighborhoods remain missing: itopk512/1024 × iterations1/2/4/8/16/32/64/128/256/512/1024/auto, width1; add width2/4 around fastest threshold candidates through refinement. Small explicit budgets avoid only obtaining excessively high recall for larger candidate pools.
- GGNN below0.99: tau0.6/1/1.5/2 × iterations1000/2000/4000/8000; if initial minimum exceeds0.85: iterations1/2/4 at tau0 and0.6.
- Four midpoint refinement rounds around0.85/0.90/0.95/0.97/0.99, preserving other parameters; GGNN also refines tau. Neighborhood goal is [threshold, threshold+0.002], not a guarantee. All settings measured once; no interpolation or cross-run best-point mixing.

## Environment, execution and artifacts

GPU1 selected after sandbox-external NVML inspection: UUID `GPU-952b1de7-77f8-dae7-f999-e528d88879b8`, V100-SXM2-32GB; GPU0 was occupied. Sandbox itself exposes no NVIDIA devices; GPU processes require the approved sandbox-external execution path. Each process records the full GPU inventory, visible device, versions, environment paths, command and source hashes. Use TCR for Ours/GGNN, cuvs_env for CAGRA; local GGNN installation from project memory, sm70, eight OMP/BLAS threads.

512D FP32 base is1.91GiB, query19.5MiB, Ours code payload0.48GiB; these are payload estimates, not measured peak memory. Small GPU validation precedes formal runs. GGNN source supports up to4096 dimensions. CAGRA large-itopk dispatch must be checked on installed binaries.

`baseline/run_laion_suite.sh <new_run_name>` only runs LAION; it does not invoke SIFT/T2I suites. `run_laion.sh` reserves a new output/log path before interpreter startup and records all stdout/stderr. JSON uses atomic replacement and records failures/signals; uncatchable termination leaves partial status to be diagnosed. Never resume query points on a newly built index as if it were the previous one. Preserve interrupted attempts and select a complete new run explicitly.

Results: `V100/anns_confirmed/LAION/<run>/`. At completion write `LAION/RUN_SELECTION.json` mapping `LAION/ours`, `LAION/cagra`, `LAION/ggnn` to whole run files with selection reasons, then run:

```bash
/home/lwx/.conda/envs/TCR/bin/python baseline/check_anns_confirmed_results.py --root V100/anns_confirmed/LAION --datasets LAION
/home/lwx/.conda/envs/TCR/bin/python draw/draw_anns_confirmed.py --root V100/anns_confirmed/LAION --datasets LAION
```

PNG only: two-panel QPS_RECALL_CLEAN.png and separate BUILD_TIME.png, three build samples/mean/sample SD. Plot actual Pareto points in0.85–0.99, no faint scatter, labels recall@10/QPS and Ours/cuVS CAGRA/GGNN. All outside-range data retained. Threshold tables list actual recall and cannot be interpreted as strictly equal recall comparisons. No algorithm ceiling claim follows from a finite grid.

## 512D launch fix and validation history

The first Ours smoke test built/quantized successfully but search failed with CUDA invalid argument. The kernel requests `(16+64)*512*2+64*16*4=86016` bytes (84KiB) dynamic shared memory, exceeding CUDA's default48KiB. Added explicit `cudaFuncSetAttribute(...MaxDynamicSharedMemorySize...)` when above48KiB, plus immediate launch-error checks in fused/dense launchers. Kernel arithmetic, tiling, clustering and quantization are unchanged. Attribute-setting/launch-check overhead remains inside the normal search call and its measured wall time.

The corrected 8192-base/32-query/512D smoke test at all32 clusters matched the independent quantized-score reference top10 exactly; maximum sorted-score error2.0862e-7. Validation originally used CUDA_LAUNCH_BLOCKING=1 for diagnosis; the formal suite runs without that override. An additional checker-only failure came from incorrectly assuming NN-Descent's C enum value; the installed API returns2. The checker now derives the enum mapping from the installed API rather than assuming its value. All failed smoke JSON/logs are retained in `run_20260914` and `run_20260914_verified`; neither contains formal performance measurements.

A formal CAGRA attempt hit its official API workspace allocation limit at B10000/itopk1024/max_iterations1024/width1 (9.765625GiB allocation). The entire failed attempt is preserved. The recovery runner records resource-limit settings separately without QPS, synchronizes, and validates a query on the same index before continuing. It does not change the allocator, split the query batch or rebuild the index in response. Other failures still stop. `run_laion_suite.sh <new_run> <verified_cache>` can reuse preserved GT; each method validates normalized-data and GT hashes. Final selection uses whole complete runs.
