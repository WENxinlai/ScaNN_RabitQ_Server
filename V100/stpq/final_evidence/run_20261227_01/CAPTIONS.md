# Figure captions

### system

P8.5 relative to cuVS IVF-RaBitQ individual at common recall targets. The left panel uses independent query retests after grid selection. The right panel uses the median of five paired build-time ratios. Bars indicate pointwise 95% bootstrap intervals.

Source files include MAIN.csv and BUILD.csv.

### coverage

P8.5 across five partition seeds. Rejected requests remain in the denominator. Each split has five build attempts and one to three targets per attempt.

Source files include COVERAGE.csv.

### transfer

P8.5 retention uses a single fixed index from each same-partition pool, including the primary index. Only seed 100 used the complete grid. An asterisk marks an identical setting. Miss denotes failure on the evaluated points.

Source files include REQUESTS_75.csv.

### equal_bytes

Equal index size on the P8 full-training spherical partitions of LAION Image S100–102. Both indices occupy 646,970,884 bytes. The right panel shows minimum observed mean rows per query at recall@10 of at least 0.97.

Source files include LAION_CASE.csv.

### dedup

Host-to-host cross-set duplicate detection. Bars show five-round medians with interquartile ranges. Both paths verify Top10 candidates against a resident FP32 base. Cohere uses a validation split. Original-order LAION uses retrospective selection.

Source files include DEDUP.csv.

### ann

Seed 100 discovery curves use P8.5 for Ours and P8 for native cuVS. Hollow diamonds denote independent P8.5 retests. Lines connect nondominated observations only. The labels 1K and 10K denote query batch sizes.

Source files include ANN_POINTS.csv.

### ann_appendix

Historical cuVS baselines from P8 and its earlier stage-2 sources. Protocols differ, so these curves are descriptive only. Lines connect nondominated observations only. The labels 1K and 10K denote query batch sizes.

Source files include ANN_POINTS.csv.
