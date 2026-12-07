# Shared plotting style

Entry: `baseline/stpq/plot_style.py`. Current stage-2 and W3 report generators share these definitions. Old figures remain at their historical paths; refreshed versions are written under `presentation/`.

Use `style(method, context="partition"|"query", dataset=...)`, `line_kwargs`, or `bar_kwargs`. `emeans` resolves by context; SIFT query labels explicitly say FP16 fallback. Unknown identifiers raise rather than silently displaying an internal name.

Okabe–Ito has eight base colors. Each comparison uses fixed color/marker/hatch combinations; curves additionally differ by line style. Ours is first in the legend/order and has a stronger outline. With nine query methods, green is shared by E-means/CAGRA, distinguished by triangle direction and hatch/line.

Bar values are annotated. Partition preparation includes training, final assignment, ordering and required setup; use Clustering Only only for an independently measured training-only interval. Active peak, NVML process peak and resident index storage must be separately titled and never merged. Missing memory observations are N/A.

Regenerate completed five-dataset plots: `python -m baseline.stpq.plot_final_results`. Inputs are original RESULT.json records; SOURCES.json and source_records preserve exact provenance. Output is V100/e2e_final/presentation/. No GPU benchmarks run.

|Key|Display label|Color|Marker|Hatch|
|---|---|---|---|---|
|ours|Ours (Spherical + STPQ)|#0072B2|o|``|
|fp16|Full FP16 (No Quantization)|#E69F00|s|`//`|
|original|Legacy (ScaNN + RaBitQ)|#CC79A7|D|`xx`|
|emeans_query|E-means + STPQ|#009E73|^|`\\`|
|rabitq_individual|cuVS IVF-RaBitQ (individual)|#D55E00|v|`..`|
|rabitq_fast|cuVS IVF-RaBitQ (fast)|#56B4E9|P|`++`|
|flat|cuVS IVF-Flat|#F0E442|X|`oo`|
|pq|cuVS IVF-PQ|#000000|*|`**`|
|cagra|CAGRA|#009E73|>|`--`|
|spherical_f1|Spherical K-Means (Ours, frac=1)|#0072B2|o|``|
|spherical_f05|Spherical K-Means (Ours, frac=0.5)|#56B4E9|s|`//`|
|faiss_f1|Faiss GPU Spherical (frac=1)|#E69F00|^|`\\`|
|faiss_f05|Faiss GPU Spherical (frac=0.5)|#F0E442|v|`..`|
|balanced|cuVS Balanced / Hierarchical|#009E73|D|`xx`|
|ordinary|Ordinary K-Means (GPU)|#000000|P|`++`|
|cg3|ScaNN CG3 (15 warm + 3 refine)|#CC79A7|X|`oo`|
|emeans_partition|E-means (GPU)|#D55E00|*|`--`|
|full_scann|Full GPU-ScaNN (Cholesky)|#000000|h|`**`|
|spherical_100|Spherical K-Means (Ours, up to 100 iterations)|#56B4E9|d|`OO`|
|warm_only|Spherical warm-start only + AVQ assignment|#0072B2|p|`///`|
|stpq|STPQ|#0072B2|o|``|
|rabitq|TCR-RaBitQ (8-bit)|#CC79A7|D|`xx`|
|fp16_tiled|Full FP16 (No Quantization, K-tiled)|#009E73|^|`\\`|
|nemo|NeMo Curator (cached partitions)|#D55E00|v|`..`|
|semhash|SemHash (CPU USearch)|#009E73|^|`\\`|
