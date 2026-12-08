# Why faster than cuVS IVF-RaBitQ

Completed query pipelines: 14/14; complete-QPS points: 208/208; Nsight Systems profiles: 6/6.

Same original native cuVS centers/labels and validated hashes; original independent queries and exact cosine Top-10 GT. Fixed identical cuVS partition; Cluster-Centric (No Quantization) is FP16 with K-tiling.

E1 budgets stay fixed at LAION32/Cohere96 for every batch; small-batch Recall is reported without retuning. E2 sweeps all13 approved budgets and selects fastest measured mean-Recall qualifying points (.95/.95/.90), no interpolation. The two directional Recall ranges and qualification flags are retained. E3 uses one prepared index for both QT variants. Complete QPS uses 2 warmups + 3×3 synchronized wall-clock per direction, GPU FP32 query to GPU Top10.

## Observed attribution

- LAION: representation/cluster-centric implementation step 4.686×; additional STPQ step 1.152×; fused merge/rerank step 1.063×. Cumulative Ours/individual = 5.743× at the prescribed threshold.
- COHERE: representation/cluster-centric implementation step 3.189×; additional STPQ step 2.315×; fused merge/rerank step 1.111×. Cumulative Ours/individual = 8.203× at the prescribed threshold.
- GIST: representation/cluster-centric implementation step 2.509×; additional STPQ step 3.345×; fused merge/rerank step 1.060×. Cumulative Ours/individual = 8.893× at the prescribed threshold.

- LAION: Ours/individual changes from 1.528× at batch1 to 4.914× at batch10000. These points use identical fixed search budgets; report the actual recalls in the batch table.
- COHERE: Ours/individual changes from 1.731× at batch1 to 7.533× at batch10000. These points use identical fixed search budgets; report the actual recalls in the batch table.
- LAION: QT32/QT16 complete-query speedup 1.021×; Stage1 speedup 1.035×; modeled head-candidate payload requests reduced 1.912×. Request reduction is not the same as DRAM traffic reduction.
- COHERE: QT32/QT16 complete-query speedup 0.996×; Stage1 speedup 0.995×; modeled head-candidate payload requests reduced 1.969×. Request reduction is not the same as DRAM traffic reduction.

These adjacent factors are measured implementation contrasts. They need not be independent or imply that each mechanism yields the same factor in other configurations.

## E2 four-step results

|Dataset|Method|Budget|Recall|Min directional recall|QPS|Group-mean SD (s)|Speedup vs individual|
|---|---|---|---|---|---|---|---|
|LAION|Ours (Cluster-Centric + STPQ)|32|0.9556|0.9556|6.625e+05|7.333e-06|5.743|
|LAION|STPQ (Unfused Merge + Rerank)|32|0.9556|0.9556|6.23e+05|1.321e-05|5.401|
|LAION|Cluster-Centric (No Quantization)|32|0.9601|0.9601|5.406e+05|1.743e-05|4.686|
|LAION|cuVS IVF-RaBitQ (individual)|32|0.96|0.96|1.154e+05|0.0405|1|
|COHERE|Ours (Cluster-Centric + STPQ)|96|0.962|0.962|3.604e+05|2.588e-05|8.203|
|COHERE|STPQ (Unfused Merge + Rerank)|96|0.962|0.962|3.243e+05|3.724e-05|7.382|
|COHERE|Cluster-Centric (No Quantization)|96|0.9672|0.9672|1.401e+05|6.888e-05|3.189|
|COHERE|cuVS IVF-RaBitQ (individual)|96|0.9672|0.9671|4.393e+04|0.03419|1|
|GIST|Ours (Cluster-Centric + STPQ)|64|0.9117|0.9117|3.657e+05|1.099e-05|8.893|
|GIST|STPQ (Unfused Merge + Rerank)|64|0.9117|0.9117|3.452e+05|3.9e-06|8.392|
|GIST|Cluster-Centric (No Quantization)|64|0.9139|0.9139|1.032e+05|4.492e-05|2.509|
|GIST|cuVS IVF-RaBitQ (individual)|64|0.9111|0.9111|4.113e+04|1.869e-05|1|

The first step changes representation and architecture together; it is not a Tensor-Core-only causal effect. STPQ includes head dimensionality reduction, two-stage selection and tail scoring. Fusion compares the same representation and Stage1, with Top-R/Top10 equality checks. tc2000 uses the existing unfused capacity fallback. MATCHED_BUDGET.csv supplies the additional common-budget comparison.

## E1 batch scaling and sharing

|Dataset|Method|Batch|Budget|Recall|QPS|vs individual|vs fast|
|---|---|---|---|---|---|---|---|
|COHERE|Cluster-Centric (No Quantization)|1|96|1|675.7|0.8865|0.979|
|COHERE|Cluster-Centric (No Quantization)|16|96|0.9562|5769|0.6275|3.284|
|COHERE|Cluster-Centric (No Quantization)|64|96|0.9609|1.532e+04|0.8232|0.8268|
|COHERE|Cluster-Centric (No Quantization)|256|96|0.9668|4.77e+04|4.273|1.682|
|COHERE|Cluster-Centric (No Quantization)|1000|96|0.9659|1.034e+05|2.538|2.519|
|COHERE|Cluster-Centric (No Quantization)|10000|96|0.9672|1.402e+05|2.928|3.178|
|COHERE|Ours (Cluster-Centric + STPQ)|1|96|1|1319|1.731|1.912|
|COHERE|Ours (Cluster-Centric + STPQ)|16|96|0.9437|1.255e+04|1.365|7.144|
|COHERE|Ours (Cluster-Centric + STPQ)|64|96|0.9562|3.749e+04|2.015|2.024|
|COHERE|Ours (Cluster-Centric + STPQ)|256|96|0.9629|1.22e+05|10.92|4.301|
|COHERE|Ours (Cluster-Centric + STPQ)|1000|96|0.9611|2.447e+05|6.007|5.963|
|COHERE|Ours (Cluster-Centric + STPQ)|10000|96|0.962|3.606e+05|7.533|8.176|
|COHERE|cuVS IVF-RaBitQ (fast)|1|96|1|690.2|0.9055|1|
|COHERE|cuVS IVF-RaBitQ (fast)|16|96|0.9562|1757|0.1911|1|
|COHERE|cuVS IVF-RaBitQ (fast)|64|96|0.9609|1.852e+04|0.9956|1|
|COHERE|cuVS IVF-RaBitQ (fast)|256|96|0.9668|2.836e+04|2.54|1|
|COHERE|cuVS IVF-RaBitQ (fast)|1000|96|0.9654|4.103e+04|1.007|1|
|COHERE|cuVS IVF-RaBitQ (fast)|10000|96|0.9663|4.41e+04|0.9213|1|
|COHERE|cuVS IVF-RaBitQ (individual)|1|96|1|762.2|1|1.104|
|COHERE|cuVS IVF-RaBitQ (individual)|16|96|0.9562|9194|1|5.234|
|COHERE|cuVS IVF-RaBitQ (individual)|64|96|0.9625|1.861e+04|1|1.004|
|COHERE|cuVS IVF-RaBitQ (individual)|256|96|0.9688|1.116e+04|1|0.3937|
|COHERE|cuVS IVF-RaBitQ (individual)|1000|96|0.9667|4.073e+04|1|0.9927|
|COHERE|cuVS IVF-RaBitQ (individual)|10000|96|0.9672|4.786e+04|1|1.085|
|LAION|Cluster-Centric (No Quantization)|1|32|1|1045|1.167|6.911|
|LAION|Cluster-Centric (No Quantization)|16|32|0.9562|1.23e+04|1.047|1.048|
|LAION|Cluster-Centric (No Quantization)|64|32|0.9594|2.904e+04|1.208|1.21|
|LAION|Cluster-Centric (No Quantization)|256|32|0.959|8.891e+04|1.747|1.831|
|LAION|Cluster-Centric (No Quantization)|1000|32|0.9601|2.63e+05|2.996|3.003|
|LAION|Cluster-Centric (No Quantization)|10000|32|0.9601|5.411e+05|4.011|4.066|
|LAION|Ours (Cluster-Centric + STPQ)|1|32|0.6|1368|1.528|9.046|
|LAION|Ours (Cluster-Centric + STPQ)|16|32|0.9313|1.663e+04|1.415|1.417|
|LAION|Ours (Cluster-Centric + STPQ)|64|32|0.9531|4.217e+04|1.755|1.757|
|LAION|Ours (Cluster-Centric + STPQ)|256|32|0.959|1.236e+05|2.427|2.545|
|LAION|Ours (Cluster-Centric + STPQ)|1000|32|0.9559|3.407e+05|3.882|3.891|
|LAION|Ours (Cluster-Centric + STPQ)|10000|32|0.9556|6.63e+05|4.914|4.982|
|LAION|cuVS IVF-RaBitQ (fast)|1|32|1|151.3|0.1689|1|
|LAION|cuVS IVF-RaBitQ (fast)|16|32|0.95|1.174e+04|0.9988|1|
|LAION|cuVS IVF-RaBitQ (fast)|64|32|0.9594|2.399e+04|0.9986|1|
|LAION|cuVS IVF-RaBitQ (fast)|256|32|0.9547|4.856e+04|0.9539|1|
|LAION|cuVS IVF-RaBitQ (fast)|1000|32|0.9596|8.755e+04|0.9975|1|
|LAION|cuVS IVF-RaBitQ (fast)|10000|32|0.9583|1.331e+05|0.9863|1|
|LAION|cuVS IVF-RaBitQ (individual)|1|32|1|895.7|1|5.921|
|LAION|cuVS IVF-RaBitQ (individual)|16|32|0.9562|1.175e+04|1|1.001|
|LAION|cuVS IVF-RaBitQ (individual)|64|32|0.9609|2.403e+04|1|1.001|
|LAION|cuVS IVF-RaBitQ (individual)|256|32|0.959|5.09e+04|1|1.048|
|LAION|cuVS IVF-RaBitQ (individual)|1000|32|0.9619|8.777e+04|1|1.002|
|LAION|cuVS IVF-RaBitQ (individual)|10000|32|0.96|1.349e+05|1|1.014|

SHARING.csv distinguishes cluster-level mean queries from effective queries per productive block. Cluster sharing=sum(m_c)/number of visited clusters; block sharing=sum(m_c on nonempty clusters)/sum(ceil(m_c/QT)). Native per-pair blocks have QT1; Ours/FP16 QT32. Guard blocks do not contribute.

## E3 QT comparison

|Dataset|Method|QT|Budget|Recall|QPS|
|---|---|---|---|---|---|
|COHERE|Ours (Cluster-Centric + STPQ)|16|96|0.962|3.623e+05|
|COHERE|Ours (Cluster-Centric + STPQ)|32|96|0.962|3.609e+05|
|LAION|Ours (Cluster-Centric + STPQ)|16|32|0.9556|6.49e+05|
|LAION|Ours (Cluster-Centric + STPQ)|32|32|0.9556|6.625e+05|

|Dataset|QT16 Stage1 ms|QT32 Stage1 ms|QT32 complete speedup|QT32 Stage1 speedup|Head payload read reduction|
|---|---|---|---|---|---|
|LAION|9.184|8.871|1.021|1.035|1.912|
|COHERE|18.5|18.6|0.9959|0.9946|1.969|

STAGES.csv includes separate Stage1 times. QT16/32 also changes block resource use and occupancy; timing alone does not isolate all causes.

## Timing variability retained

The following points have group-mean max/min above5× or group-mean sample SD above20% of the mean. All groups remain in the arithmetic mean as prescribed; no trimming or best-direction substitution. These ratios should not be interpreted as stable microarchitecture effects. Group means each cover3 calls, not individual-call distributions.

|Experiment|Dataset|Method|Batch|Budget|Min group mean (s)|Max group mean (s)|QPS|
|---|---|---|---|---|---|---|---|
|E1|COHERE|cuVS IVF-RaBitQ (fast)|16|96|0.001738|0.04468|1757|
|E1|COHERE|cuVS IVF-RaBitQ (individual)|256|96|0.008805|0.093|1.116e+04|
|E2|COHERE|cuVS IVF-RaBitQ (individual)|10000|4|0.03592|0.1167|1.977e+05|
|E2|COHERE|cuVS IVF-RaBitQ (individual)|10000|8|0.04454|0.127|1.707e+05|
|E2|COHERE|cuVS IVF-RaBitQ (individual)|10000|16|0.05858|0.1447|1.369e+05|
|E2|COHERE|cuVS IVF-RaBitQ (individual)|10000|24|0.07184|0.1556|1.163e+05|
|E2|COHERE|cuVS IVF-RaBitQ (individual)|10000|32|0.08507|0.1707|9.103e+04|
|E2|COHERE|cuVS IVF-RaBitQ (individual)|10000|48|0.11|0.1782|7.565e+04|
|E2|COHERE|cuVS IVF-RaBitQ (individual)|10000|64|0.1346|0.216|6.288e+04|
|E2|GIST|cuVS IVF-RaBitQ (individual)|1000|48|0.02065|0.1001|2.928e+04|
|E2|GIST|cuVS IVF-RaBitQ (individual)|1000|128|0.03794|0.1209|1.534e+04|
|E2|GIST|cuVS IVF-RaBitQ (individual)|1000|512|0.1091|0.1821|7497|
|E1|LAION|cuVS IVF-RaBitQ (fast)|1|32|0.001069|0.033|151.3|
|E1|LAION|cuVS IVF-RaBitQ (fast)|10000|32|0.06051|0.1437|1.331e+05|
|E1|LAION|cuVS IVF-RaBitQ (individual)|10000|32|0.06036|0.1424|1.349e+05|
|E2|LAION|cuVS IVF-RaBitQ (individual)|10000|4|0.02633|0.1114|2.463e+05|
|E2|LAION|cuVS IVF-RaBitQ (individual)|10000|16|0.04299|0.1317|1.716e+05|
|E2|LAION|cuVS IVF-RaBitQ (individual)|10000|24|0.05178|0.131|1.507e+05|
|E2|LAION|cuVS IVF-RaBitQ (individual)|10000|32|0.06036|0.1407|1.154e+05|
|E2|LAION|cuVS IVF-RaBitQ (individual)|10000|48|0.07574|0.1576|1.115e+05|
|E2|LAION|cuVS IVF-RaBitQ (individual)|10000|64|0.0908|0.1658|9.627e+04|
|E2|LAION|cuVS IVF-RaBitQ (individual)|10000|96|0.1201|0.1999|6.827e+04|

## E4 microarchitecture diagnostics

No ncu executable was found; the driver permits non-admin profiling (RmProfilingAdminOnly=0). Tool absence is not a permission-denied result. DRAM read bytes, L2 hit rate and Tensor Core activity are unavailable, never replaced with modeled values.

Nsight Systems captures3 complete calls after2 warmups via cudaProfilerStart/Stop, with CPU sampling disabled. Kernel names, launch counts, summed durations and percentage shares are in KERNELS.csv/KERNEL_CATEGORIES.csv. They come from separate profiled calls and are never used to calculate complete-QPS points. CUDA-event stage intervals can include launch gaps; summed kernel times are a different metric.

- LAION: native scan/local-selection kernel takes 53.961ms/query (94.16% of its summed GPU kernel time); Ours head scan + fused merge/rerank takes 11.387ms/query. Total GPU kernel launches/query: Ours 55, native 38.
- COHERE: native scan/local-selection kernel takes 175.242ms/query (97.14% of its summed GPU kernel time); Ours head scan + fused merge/rerank takes 22.236ms/query. Total GPU kernel launches/query: Ours 55, native 38.
- GIST: native scan/local-selection kernel takes 21.469ms/query (95.54% of its summed GPU kernel time); Ours head scan + fused merge/rerank takes 1.787ms/query. Total GPU kernel launches/query: Ours 61, native 44.

Ours does not have fewer total kernel launches in these traces. The observed advantage is concentrated in scan work and its organization, with the STPQ and fusion contributions measured separately above. Trace timing is a separate run and is not substituted for the wall-clock speedup.

|Dataset|Method|Launches / 3 queries|Kernel ms / query|Modeled read GB/s lower|Modeled read GB/s upper|
|---|---|---|---|---|---|
|COHERE|Ours (Cluster-Centric + STPQ)|165|27.68|412.8|412.8|
|COHERE|cuVS IVF-RaBitQ (individual)|114|180.4|344|4258|
|GIST|Ours (Cluster-Centric + STPQ)|183|2.664|399.4|399.4|
|GIST|cuVS IVF-RaBitQ (individual)|132|22.47|241.1|3050|
|LAION|Ours (Cluster-Centric + STPQ)|165|15.04|360.3|360.3|
|LAION|cuVS IVF-RaBitQ (individual)|114|57.31|248.7|2941|

MEMORY_READ_MODEL.csv gives exact routed-workload main-payload formulas and bounds, NOT total memory traffic or physical DRAM transactions. Native short codes/factors and per-pair LUT loads are mandatory; dynamic threshold survivors make long-code/factor/ID/query reads conditional, bounded by0 and all visited candidates. Ours models head/query and actual Top-R tail loads; source-level scale loads and distinct scale payload are separate. Routing, metadata, heap, atomics, writes and global merge traffic are excluded. Modeled effective GB/s divides these bytes by corresponding profiled scan time and can exceed physical DRAM bandwidth due to reuse/cache effects. PROTOCOL.md states formulas and scopes.


### GPU kernel time by query phase

These are summed kernel-active durations inside each of the3 NVTX query ranges, partitioned before/main/after the primary scan. They exclude host launch gaps and do not replace CUDA-event stage intervals or wall-clock QPS.

|Dataset|Method|Phase|GPU kernel ms/query|Launches/query|Kernel time share (%)|
|---|---|---|---|---|---|
|COHERE|Ours (Cluster-Centric + STPQ)|Pre-scan query preparation / routing|5.263|38|19.02|
|COHERE|Ours (Cluster-Centric + STPQ)|Stage 1 head scan|18.27|1|66.01|
|COHERE|Ours (Cluster-Centric + STPQ)|Fused merge + rerank|3.968|1|14.34|
|COHERE|Ours (Cluster-Centric + STPQ)|Post-scan merge / output|0.1775|15|0.6413|
|COHERE|cuVS IVF-RaBitQ (individual)|Pre-scan query preparation / routing|4.811|19|2.667|
|COHERE|cuVS IVF-RaBitQ (individual)|RaBitQ scan + local selection|175.2|1|97.14|
|COHERE|cuVS IVF-RaBitQ (individual)|Post-scan merge / output|0.3513|18|0.1947|
|GIST|Ours (Cluster-Centric + STPQ)|Pre-scan query preparation / routing|0.7788|38|29.23|
|GIST|Ours (Cluster-Centric + STPQ)|Stage 1 head scan|1.397|1|52.43|
|GIST|Ours (Cluster-Centric + STPQ)|Fused merge + rerank|0.3899|1|14.64|
|GIST|Ours (Cluster-Centric + STPQ)|Post-scan merge / output|0.0986|21|3.701|
|GIST|cuVS IVF-RaBitQ (individual)|Pre-scan query preparation / routing|0.8697|19|3.87|
|GIST|cuVS IVF-RaBitQ (individual)|RaBitQ scan + local selection|21.47|1|95.54|
|GIST|cuVS IVF-RaBitQ (individual)|Post-scan merge / output|0.1327|24|0.5907|
|LAION|Ours (Cluster-Centric + STPQ)|Pre-scan query preparation / routing|3.508|38|23.33|
|LAION|Ours (Cluster-Centric + STPQ)|Stage 1 head scan|8.741|1|58.13|
|LAION|Ours (Cluster-Centric + STPQ)|Fused merge + rerank|2.646|1|17.6|
|LAION|Ours (Cluster-Centric + STPQ)|Post-scan merge / output|0.1425|15|0.9474|
|LAION|cuVS IVF-RaBitQ (individual)|Pre-scan query preparation / routing|3.112|19|5.43|
|LAION|cuVS IVF-RaBitQ (individual)|RaBitQ scan + local selection|53.96|1|94.16|
|LAION|cuVS IVF-RaBitQ (individual)|Post-scan merge / output|0.2326|18|0.4058|


### Main scan kernel launch geometry

Kernel launches and CUDA thread blocks are different counts. Each scan call launches one scan kernel containing the following number of blocks; Ours includes guard blocks beyond its productive query tiles. Register/shared-memory metadata is not a measurement of Tensor Core activity.

|Dataset|Method|Kernel|Blocks/launch|Threads/block|Registers/thread|Dynamic shared bytes/block|Launches / 3 queries|
|---|---|---|---|---|---|---|---|
|COHERE|Ours (Cluster-Centric + STPQ)|fused_rank(const float *, const int *, const signed char *, const __half *, const __half *, const int *, int, int, int, int, int, int *, float *, int *, float *)|10000|128|40|1536|3|
|COHERE|Ours (Cluster-Centric + STPQ)|void head_scan<(int)32>(const __half *, const __half *, int, const int *, const int *, const int *, const int *, const float *, const int *, const int *, const int *, int, int, float *, int *)|32000|64|124|14336|3|
|COHERE|cuVS IVF-RaBitQ (individual)|cuvs::neighbors::ivf_rabitq::detail::computeInnerProductsWithLUT16OptBlockSort(cuvs::neighbors::ivf_rabitq::detail::<unnamed>::ComputeInnerProductsKernelParams)|960000|256|85|19472|3|
|GIST|Ours (Cluster-Centric + STPQ)|fused_rank(const float *, const int *, const signed char *, const __half *, const __half *, const int *, int, int, int, int, int, int *, float *, int *, float *)|1000|128|40|1024|3|
|GIST|Ours (Cluster-Centric + STPQ)|void head_scan<(int)16>(const __half *, const __half *, int, const int *, const int *, const int *, const int *, const float *, const int *, const int *, const int *, int, int, float *, int *)|4000|64|93|12288|3|
|GIST|cuVS IVF-RaBitQ (individual)|cuvs::neighbors::ivf_rabitq::detail::computeInnerProductsWithLUT16OptBlockSort(cuvs::neighbors::ivf_rabitq::detail::<unnamed>::ComputeInnerProductsKernelParams)|64000|256|85|20456|3|
|LAION|Ours (Cluster-Centric + STPQ)|fused_rank(const float *, const int *, const signed char *, const __half *, const __half *, const int *, int, int, int, int, int, int *, float *, int *, float *)|10000|128|40|512|3|
|LAION|Ours (Cluster-Centric + STPQ)|void head_scan<(int)32>(const __half *, const __half *, int, const int *, const int *, const int *, const int *, const float *, const int *, const int *, const int *, int, int, float *, int *)|12000|64|124|18432|3|
|LAION|cuVS IVF-RaBitQ (individual)|cuvs::neighbors::ivf_rabitq::detail::computeInnerProductsWithLUT16OptBlockSort(cuvs::neighbors::ivf_rabitq::detail::<unnamed>::ComputeInnerProductsKernelParams)|320000|256|85|17108|3|


### Three largest kernels per profile

|Dataset|Method|Kernel|Launches/query|ms/query|GPU kernel time share (%)|
|---|---|---|---|---|---|
|LAION|Ours (Cluster-Centric + STPQ)|void head_scan<(int)32>(const __half *, const __half *, int, const int *, const int *, const int *, const int *, const float *, const int *, const int *, const int *, int, int, float *, int *)|1.0|8.740815666666666|58.12581082040229|
|LAION|Ours (Cluster-Centric + STPQ)|fused_rank(const float *, const int *, const signed char *, const __half *, const __half *, const int *, int, int, int, int, int, int *, float *, int *, float *)|1.0|2.6461283333333334|17.59656773181844|
|LAION|Ours (Cluster-Centric + STPQ)|volta_sgemm_128x64_tn|1.0|1.4322|9.524029499266048|
|LAION|cuVS IVF-RaBitQ (individual)|cuvs::neighbors::ivf_rabitq::detail::computeInnerProductsWithLUT16OptBlockSort(cuvs::neighbors::ivf_rabitq::detail::<unnamed>::ComputeInnerProductsKernelParams)|1.0|53.960602333333334|94.16380879769252|
|LAION|cuVS IVF-RaBitQ (individual)|volta_sgemm_128x128_tn|1.0|1.4762213333333332|2.576076199379367|
|LAION|cuVS IVF-RaBitQ (individual)|cuvs::neighbors::ivf_rabitq::detail::precomputeAllLUTs_bf16_simple(const float *, __half *, unsigned long, unsigned long)|1.0|0.472458|0.8244616044520721|
|COHERE|Ours (Cluster-Centric + STPQ)|void head_scan<(int)32>(const __half *, const __half *, int, const int *, const int *, const int *, const int *, const float *, const int *, const int *, const int *, int, int, float *, int *)|1.0|18.268295666666667|66.00537626068662|
|COHERE|Ours (Cluster-Centric + STPQ)|fused_rank(const float *, const int *, const signed char *, const __half *, const __half *, const int *, int, int, int, int, int, int *, float *, int *, float *)|1.0|3.967843|14.336256372082195|
|COHERE|Ours (Cluster-Centric + STPQ)|volta_sgemm_128x64_tn|1.0|2.151164|7.77239386800179|
|COHERE|cuVS IVF-RaBitQ (individual)|cuvs::neighbors::ivf_rabitq::detail::computeInnerProductsWithLUT16OptBlockSort(cuvs::neighbors::ivf_rabitq::detail::<unnamed>::ComputeInnerProductsKernelParams)|1.0|175.24210733333334|97.1385626186249|
|COHERE|cuVS IVF-RaBitQ (individual)|volta_sgemm_128x128_tn|1.0|2.1588756666666664|1.196687727187791|
|COHERE|cuVS IVF-RaBitQ (individual)|volta_sgemm_128x64_nn|1.0|0.7968726666666667|0.4417149885263151|
|GIST|Ours (Cluster-Centric + STPQ)|void head_scan<(int)16>(const __half *, const __half *, int, const int *, const int *, const int *, const int *, const float *, const int *, const int *, const int *, int, int, float *, int *)|1.0|1.3967433333333332|52.430016651559974|
|GIST|Ours (Cluster-Centric + STPQ)|fused_rank(const float *, const int *, const signed char *, const __half *, const __half *, const int *, int, int, int, int, int, int *, float *, int *, float *)|1.0|0.3898973333333333|14.635705208830183|
|GIST|Ours (Cluster-Centric + STPQ)|volta_sgemm_128x64_tn|1.0|0.30069266666666666|11.287200120519856|
|GIST|cuVS IVF-RaBitQ (individual)|cuvs::neighbors::ivf_rabitq::detail::computeInnerProductsWithLUT16OptBlockSort(cuvs::neighbors::ivf_rabitq::detail::<unnamed>::ComputeInnerProductsKernelParams)|1.0|21.469042|95.53910378185745|
|GIST|cuVS IVF-RaBitQ (individual)|volta_sgemm_128x32_tn|1.0|0.3517643333333333|1.565381871677797|
|GIST|cuVS IVF-RaBitQ (individual)|volta_sgemm_32x32_sliced1x4_nn|1.0|0.182453|0.8119317155516879|

All figures use original measurements, high-contrast colors and PNG only; no polished inputs. Source, partition, native-library hashes and GPU interference checks are retained. No root production or cuVS core source is modified.
