# Fixed cuVS partition: Quantization–Kernel Co-Design

Completed method/dataset pipelines: 12/12. Aggregated measured points: 260/260.

All four methods share each dataset’s exported native FP32 centers and original-ID labels. Native balanced L2 clustering: K2000, 20 iterations, sample limit 512000, sampling seed137. Representation parameters remain frozen; PCA is retrained using base residuals only.

GPU FP32 query → GPU Top-10. Each forward/reverse sweep uses 2 warmups + 3 groups × 3 calls; QPS is batch / mean per-call synchronized wall time. No file I/O, H2D/D2H, JIT, GT, or static preparation in query timing.

Recall is the mean of the two directional observations, matching the existing stage-2 convention; min/max are retained in CSV. Native repeated-search variation also occurs with the unmodified library (setup/RECALL_REPEATABILITY.json). The initial overly strict equality assertion was removed after diagnosis; completed native query timings were preserved byte-for-byte and only its remaining two preparations were resumed. No best-direction selection.

Preparation is 1 warmup + 3 fresh representations on one fixed partition. Total includes PCA/rotation/encoding/layout/static preparation and common zero handling, but excludes partition generation. Encoding means residual rotation plus code/head/scales generation; native rotation-matrix construction and scaling setup are in total preparation. FP16 encoding is N/A; conversion/layout remains in total.

Index bytes are pointer-deduplicated retained index buffers, including metadata, rotation, centers and original-ID/zero maps. Native retained construction workspaces are listed separately. These are allocation payloads, not NVML process peaks or memory-pool reservations.

GIST all 1M rows participate in native partitioning. Its 10 zero vectors are then handled identically as a cosine-zero side list; nonzero labels are unchanged. Zero-query output uses deterministic original IDs. No exact full-vector rerank is introduced.

Ours/FP16 use the L2 routing objective 2q·c−||c||². Native routing uses its rotated FP32 L2 implementation. ROUTING_AUDIT.csv reports every budget across the full query set; any numerical boundary differences are disclosed and are not identical-candidate claims.

|Dataset|Batch|Method|Actual recall|QPS at threshold|Ours / method|
|---|---:|---|---:|---:|---:|
|LAION|1000|Ours|0.955900|340696.6|1.000|
|LAION|1000|Full FP16 (No Quantization, K-tiled)|0.960100|264468.9|1.288|
|LAION|1000|cuVS IVF-RaBitQ (individual)|0.961750|84764.2|4.019|
|LAION|1000|cuVS IVF-RaBitQ (fast)|0.959850|87578.4|3.890|
|LAION|10000|Ours|0.955640|662500.6|1.000|
|LAION|10000|Full FP16 (No Quantization, K-tiled)|0.960140|540421.3|1.226|
|LAION|10000|cuVS IVF-RaBitQ (individual)|0.959980|112985.5|5.864|
|LAION|10000|cuVS IVF-RaBitQ (fast)|0.958210|134729.6|4.917|
|COHERE|1000|Ours|0.961100|245252.5|1.000|
|COHERE|1000|Full FP16 (No Quantization, K-tiled)|0.965900|103324.5|2.374|
|COHERE|1000|cuVS IVF-RaBitQ (individual)|0.966700|40643.6|6.034|
|COHERE|1000|cuVS IVF-RaBitQ (fast)|0.975200|34222.3|7.166|
|COHERE|10000|Ours|0.962020|360619.7|1.000|
|COHERE|10000|Full FP16 (No Quantization, K-tiled)|0.967160|140044.3|2.575|
|COHERE|10000|cuVS IVF-RaBitQ (individual)|0.967155|45275.4|7.965|
|COHERE|10000|cuVS IVF-RaBitQ (fast)|0.966185|48249.1|7.474|
|GIST|1000|Ours|0.911700|365635.6|1.000|
|GIST|1000|Full FP16 (No Quantization, K-tiled)|0.913900|102982.8|3.550|
|GIST|1000|cuVS IVF-RaBitQ (individual)|0.911050|40949.5|8.929|
|GIST|1000|cuVS IVF-RaBitQ (fast)|0.910000|41120.1|8.892|

Thresholds: LAION/Cohere .95, GIST .90. Fastest observed qualifying point per method, no interpolation; actual recalls can differ. Not a strictly equal-recall speedup.

|Dataset|Method|Preparation mean ± sd (s)|Encoding (s)|Index MiB|Retained build workspace MiB|
|---|---|---:|---:|---:|---:|
|LAION|Ours|0.184995 ± 0.101582|0.146899|756.795|0.000|
|LAION|Full FP16 (No Quantization, K-tiled)|0.057886 ± 0.065102|N/A|982.491|0.000|
|LAION|cuVS IVF-RaBitQ (individual)|0.416720 ± 0.115013|0.317017|518.811|9.809|
|LAION|cuVS IVF-RaBitQ (fast)|0.183394 ± 0.000786|0.156664|518.811|9.809|
|COHERE|Ours|0.315184 ± 0.130531|0.179122|969.428|0.000|
|COHERE|Full FP16 (No Quantization, K-tiled)|0.030992 ± 0.000157|N/A|1482.162|0.000|
|COHERE|cuVS IVF-RaBitQ (individual)|0.506878 ± 0.000723|0.468911|771.110|15.029|
|COHERE|cuVS IVF-RaBitQ (fast)|0.294916 ± 0.042425|0.231526|771.110|15.029|
|GIST|Ours|0.356310 ± 0.004847|0.260052|1138.087|0.000|
|GIST|Full FP16 (No Quantization, K-tiled)|0.052936 ± 0.000541|N/A|1849.820|0.000|
|GIST|cuVS IVF-RaBitQ (individual)|0.808785 ± 0.130905|0.600769|956.936|16.370|
|GIST|cuVS IVF-RaBitQ (fast)|0.520710 ± 0.133057|0.306432|956.936|16.370|

Routing audit sum of query/budget set differences: 812. See per-method CSV (the two RaBitQ encoders repeat the routing audit).

Curves are strict Pareto frontiers of original RAW.csv points, joined by straight lines; no smoothing, synthetic points or polished inputs. Native cuVS is the preserved local VERSION26.06.00 source/archive, with isolated export/measurement instrumentation. Historical figures are untouched.

## Final assessment

At the prescribed recall thresholds, Ours achieves 3.890–8.892× the QPS of the faster of the two native RaBitQ variants, and 1.226–3.550× K-tiled Full FP16. All 20 selected method/workload points meet their threshold in both sweep directions. These are threshold-qualified comparisons with differing measured recalls, not interpolated equal-recall ratios. The fixed-partition measurements support a quantization–query design advantage at these targets; they do not establish dominance at every recall.

Ours retains less index memory than Full FP16 and more than native 8-bit RaBitQ. Preparation time must be read alongside its three-trial standard deviation: Ours is faster than individual RaBitQ on all three datasets, while fast RaBitQ has lower mean total preparation on LAION and Cohere. Pure encoding and total preparation are separately reported above.

Final audit: 36 formal preparations, 260 aggregated points, 1,560 directional group means and 4,680 timed calls passed. Partition hashes match across methods, raw aggregation and strict Pareto selection are verified, original production/cuVS sources are unchanged, and 312 GPU monitor samples found no foreign GPU process. See FINAL_AUDIT.json. The serial GPU6 queue completed and released the GPU. The initial assertion failure and recovery remain archived as described above.
