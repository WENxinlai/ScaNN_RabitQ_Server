# Fixed-partition pure quantization comparison

Completed: 15/15 method–dataset jobs, 45/45 formal fresh builds. No query kernel is measured.

Observed: STPQ total preparation is 0.133 / 0.257 / 0.364 s for LAION / Cohere / GIST, respectively (2.672× / 2.458× / 1.907× faster than individual-mode native preparation). STPQ resident storage is below Full FP16 but above both native RaBitQ and 2-bit/dim PQ. Full FP16 remains the fastest preparation reference. STPQ full neighbor-pair RMSE is below individual-mode RaBitQ on all three datasets; Full FP16 has lower random-pair RMSE on GIST. These are configuration-specific observations.

**Native fast anomaly:** several formal neighbor-pair RMSE repeats are dominated by large finite errors. Separate full-base consistency diagnostics reproduce inconsistent native codes/factors. All formal observations remain in means, SDs and plots; they do not establish the inherent accuracy of the RaBitQ algorithm. See the diagnostic section below.

Native cuVS K=2000 centers/labels are reused and SHA256 checked. LAION 990,448 × 512, Cohere 1M × 768, GIST 1M × 960; head dimensions 256/192/160. OpenAI is excluded because no matching partition cache exists. GPU6 V100, CPU16–23, serial independent method processes, one full warm-up + three fresh builds each. Every trial relearns PCA/codebooks/rotation; fixed seed does not imply a cached model.

## Measurement boundaries

- Total preparation: GPU FP32 base and fixed centers/labels already resident; includes common zero-vector mapping, residual preparation, transform/codebook training, encoding and index layout. Excludes partitioning, disk/H2D, error evaluation and exact GT construction. Encoding includes applying the learned residual/rotation transform and generating codes/factors, excludes transform training and layout. FP16 encoding is conversion; sorting/layout is separate. Native encoding uses the existing instrumented per-cluster encode interval; outer wall-clock total includes native setup/rotation generation/layout.
- Residual PQ: global standard residual codebooks, 4D subspaces, 256 FP32 centroids/subspace, uint8 codes (2 bits/dim), 100,000 base-only training samples, seed 100, 20 full Lloyd iterations, keep empty centroids. PyTorch GPU batching uses 8 subspaces and 4,096 rows. No OPQ/AVQ. Atomic FP32 reductions may introduce repeat-to-repeat training differences despite fixed sampling.
- Random: fixed seed 100, 100,000 query/base ID pairs. Neighbors: every real test query paired with its exhaustive FP32 Top-100 (10K/10K/1K queries). TF32 off; eight full-base FP64 boundary checks per dataset. All methods/repeats share pair hashes. Exact dot products and estimates use FP32 inputs; squared differences sum in FP64. Pair IDs/GT are retained in the ignored cache with hashes; ERROR_BLOCKS_*.csv contains all raw per-block squared-error sums/counts, sufficient to reproduce every reported RMSE.
- STPQ full: FP32 query projection, stored FP16 head, int8 tail and FP16 group scales, production FP16 tail dequantization; retains center correction. Head-only includes the same center correction. Native RaBitQ: unpack original 1+7 bits and use original extra factors/rotation, evaluating the full affine distance estimator in FP32 and converting to inner product under the normalized-base convention; no LUT16, query quantization or query kernels. Does not substitute a naive int8 vector reconstruction. Full FP16 reports actual rounding error, not zero. GIST 10 zero rows are uniformly mapped to exact score 0.
- This compares the approved frozen method configurations, not an equal-bit-budget optimum: STPQ stores an FP16 head plus int8 tail and FP16 group scales; native RaBitQ uses 8 code bits/dimension plus factors; Residual PQ uses 2 code bits/dimension plus codebooks; Full FP16 uses 16 bits/dimension.
- Resident storage counts actual required tensors/native buffers once by pointer, plus original-ID mapping/zero sidecar. No original FP32 base or quality-only inverse mappings/copies are counted. Native retained build workspaces are separate. NVML is sampled by the external queue at requested 10 ms; only per-trial build windows enter peaks. Peaks include base/context/pools, can miss short transients, and are not instantaneous hardware maxima. Torch active peak excludes native CUDA allocations. Main bars show mean ± sample SD of three peaks; max-of-three also reported. Raw NVML timestamps and worst sample gaps are retained.
- Time and RMSE panels use log axes to show the wide dynamic range; storage and peak panels are linear. CSVs are authoritative; no polished data. Figures are PNG only. Three-build sample SD is shown even when zero; no synthetic variability.

## LAION

| Method | Total s | Encoding s | Random RMSE | Neighbor RMSE | Resident MiB | NVML peak MiB | Torch active peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ours (STPQ) | 0.132938 ± 0.000411 | 0.087706 ± 0.000184 | 3.97461e-05 ± 0 | 3.72825e-05 ± 0 | 756.795 ± 0 | 6244 ± 0 | 3899.86 ± 0 |
| cuVS RaBitQ (individual) | 0.355179 ± 0.00459 | 0.318494 ± 0.00138 | 0.000174555 ± 0 | 0.000104776 ± 0 | 518.811 ± 0 | 6799.33 ± 4.62 | 3897.15 ± 4.69 |
| cuVS RaBitQ (fast) | 0.194549 ± 0.00234 | 0.157624 ± 0.00188 | 0.000329189 ± 2.15e-06 | 0.0344294 ± 0.0593 | 518.811 ± 0 | 6799.33 ± 4.62 | 3897.15 ± 4.69 |
| Residual PQ | 4.63052 ± 0.000705 | 1.51236 ± 0.000378 | 0.00920039 ± 2.54e-06 | 0.0120846 ± 3.8e-07 | 136.661 ± 0 | 6204 ± 0 | 3899.86 ± 0 |
| Full FP16 | 0.0290067 ± 0.000743 | 0.00398279 ± 6.42e-06 | 7.75183e-05 ± 0 | 0.00012276 ± 0 | 982.491 ± 0 | 6194 ± 0 | 3899.31 ± 0 |

| Method | NVML max-of-three MiB | Retained build workspace MiB | Largest sample gap ms |
|---|---:|---:|---:|
| Ours (STPQ) | 6244.000 | 0.000 | 16.971 |
| cuVS RaBitQ (individual) | 6802.000 | 9.809 | 20.385 |
| cuVS RaBitQ (fast) | 6802.000 | 9.809 | 10.528 |
| Residual PQ | 6204.000 | 0.000 | 159.364 |
| Full FP16 | 6194.000 | 0.000 | 10.448 |

STPQ head-only reference RMSE: random 0.0068975296 ± 0, neighbors 0.022308875 ± 0. This is not the full-representation main bar.

![LAION four-panel comparison](LAION/QUANT_COMPARISON.png)

## COHERE

| Method | Total s | Encoding s | Random RMSE | Neighbor RMSE | Resident MiB | NVML peak MiB | Torch active peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ours (STPQ) | 0.257413 ± 0.015 | 0.176094 ± 0.000386 | 4.1769e-05 ± 0 | 3.71391e-05 ± 0 | 969.428 ± 0 | 9226 ± 0 | 5893.06 ± 0 |
| cuVS RaBitQ (individual) | 0.632645 ± 0.105 | 0.470509 ± 0.00264 | 8.27337e-05 ± 0 | 5.69573e-05 ± 0 | 771.11 ± 0 | 10099.3 ± 53.3 | 5890.35 ± 4.69 |
| cuVS RaBitQ (fast) | 0.287042 ± 0.00268 | 0.233812 ± 0.00177 | 0.000134645 ± 4.16e-06 | 0.0511794 ± 0.0619 | 771.11 ± 0 | 10099.3 ± 60 | 5890.35 ± 4.69 |
| Residual PQ | 6.955 ± 0.000975 | 2.284 ± 0.00039 | 0.00594917 ± 1.34e-07 | 0.00824192 ± 8.29e-07 | 201.174 ± 0 | 9186 ± 0 | 5893.06 ± 0 |
| Full FP16 | 0.042978 ± 0.000698 | 0.006012 ± 4.32e-06 | 4.54139e-05 ± 0 | 4.59584e-05 ± 0 | 1482.16 ± 0 | 9176 ± 0 | 5892.27 ± 0 |

| Method | NVML max-of-three MiB | Retained build workspace MiB | Largest sample gap ms |
|---|---:|---:|---:|
| Ours (STPQ) | 9226.000 | 0.000 | 42.908 |
| cuVS RaBitQ (individual) | 10134.000 | 15.029 | 141.697 |
| cuVS RaBitQ (fast) | 10134.000 | 15.029 | 19.857 |
| Residual PQ | 9186.000 | 0.000 | 140.476 |
| Full FP16 | 9176.000 | 0.000 | 10.964 |

STPQ head-only reference RMSE: random 0.0077020056 ± 0, neighbors 0.012253588 ± 0. This is not the full-representation main bar.

![COHERE four-panel comparison](COHERE/QUANT_COMPARISON.png)

## GIST

| Method | Total s | Encoding s | Random RMSE | Neighbor RMSE | Resident MiB | NVML peak MiB | Torch active peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ours (STPQ) | 0.363762 ± 0.000862 | 0.256145 ± 0.000241 | 1.18154e-05 ± 0 | 1.10497e-05 ± 0 | 1138.09 ± 0 | 11430 ± 0 | 9612.78 ± 0 |
| cuVS RaBitQ (individual) | 0.693675 ± 0.0194 | 0.603824 ± 0.00465 | 5.78311e-05 ± 0 | 3.7725e-05 ± 0 | 956.936 ± 0 | 12495.3 ± 53.3 | 7363.63 ± 4.69 |
| cuVS RaBitQ (fast) | 0.455644 ± 0.104 | 0.309969 ± 0.00477 | 8.48545e-05 ± 1.17e-06 | 0.16452 ± 0.163 | 956.936 ± 0 | 12484.7 ± 53.3 | 7363.63 ± 4.69 |
| Residual PQ | 8.70385 ± 0.00133 | 2.8574 ± 0.000558 | 0.00538199 ± 7.62e-07 | 0.00723318 ± 9.11e-07 | 248.601 ± 0 | 11390 ± 0 | 8461.15 ± 0 |
| Full FP16 | 0.0663162 ± 0.000461 | 0.00751214 ± 1.27e-06 | 9.63611e-06 ± 0 | 1.24145e-05 ± 0 | 1849.82 ± 0 | 13210 ± 0 | 11028.9 ± 0 |

| Method | NVML max-of-three MiB | Retained build workspace MiB | Largest sample gap ms |
|---|---:|---:|---:|
| Ours (STPQ) | 11430.000 | 0.000 | 19.294 |
| cuVS RaBitQ (individual) | 12530.000 | 16.370 | 156.273 |
| cuVS RaBitQ (fast) | 12530.000 | 16.370 | 98.559 |
| Residual PQ | 11390.000 | 0.000 | 138.573 |
| Full FP16 | 13210.000 | 0.000 | 10.638 |

STPQ head-only reference RMSE: random 0.001719508 ± 0, neighbors 0.0033317287 ± 0. This is not the full-representation main bar.

![GIST four-panel comparison](GIST/QUANT_COMPARISON.png)

## Native fast error observations and separate diagnosis

Large finite errors occurred in a few native fast near-neighbor blocks. All formal trials are retained, including the large errors; no best-repeat selection or rerun substitution. Arithmetic mean ± SD is shown. On log axes, errorbar lower ends are clipped to positive values when SD exceeds the mean; the exact SD remains in the table/CSV. The original anomalous index was destroyed during independent rebuilding, so later diagnostics cannot prove the exact historical trigger.

| Dataset | Trial (0-based) | Neighbor RMSE |
|---|---:|---:|
| LAION | 2 | 0.1028927502 |
| COHERE | 0 | 0.1199918008 |
| COHERE | 1 | 0.03345435002 |
| GIST | 1 | 0.3261783845 |
| GIST | 2 | 0.1673289766 |

LAION: six separate untimed fresh native-fast rebuilds, full-base self-distance consistency checks. Found 7 row/rebuild instances with self-IP error > 0.01; direct FP64 checks of the copied original factors against the decoded code/residual identity confirm inconsistency in the retained native output. This supports native-output instability, not a clean estimate of typical fast-mode quantization error. Raw factor identity comparisons and checks are in diagnostics/LAION/. These are diagnostic observations, excluded from all performance/error bars.

COHERE: six separate untimed fresh native-fast rebuilds, full-base self-distance consistency checks. Found 2 row/rebuild instances with self-IP error > 0.01; direct FP64 checks of the copied original factors against the decoded code/residual identity confirm inconsistency in the retained native output. This supports native-output instability, not a clean estimate of typical fast-mode quantization error. Raw factor identity comparisons and checks are in diagnostics/COHERE/. These are diagnostic observations, excluded from all performance/error bars.

GIST: six separate untimed fresh native-fast rebuilds, full-base self-distance consistency checks. Found 3 row/rebuild instances with self-IP error > 0.01; direct FP64 checks of the copied original factors against the decoded code/residual identity confirm inconsistency in the retained native output. This supports native-output instability, not a clean estimate of typical fast-mode quantization error. Raw factor identity comparisons and checks are in diagnostics/GIST/. These are diagnostic observations, excluded from all performance/error bars.

Read-only source inspection found a candidate synchronization issue: `quantizer_gpu.cu:blockReduceSumdup` (around lines 226–239) reuses shared partial sums and returns without a trailing block barrier; fast factor generation invokes it repeatedly (around lines 403, 430–433). This is a hypothesis, not a verified root cause: no cuVS source was modified or repaired. The formal fast results describe this frozen implementation, and large-error repeats must not be interpreted as the inherent accuracy of the RaBitQ algorithm.
## Reproduction and evidence

`python -m baseline.stpq.pure_quant_comparison.queue` runs the protected GPU6 queue. `report` regenerates tables/PNGs; `audit` verifies completeness, raw aggregation, hashes and sampling. See PROTOCOL.md, SOURCE_LOCK.json, setup/CORRECTNESS.json, ground_truth/*/RESULT.json, per-method TRIALS/INVENTORY/WINDOWS/ERROR_BLOCKS and logs/*_NVML.csv. Measurements remain pending until QUEUE_STATUS is complete and FINAL_AUDIT passes.
