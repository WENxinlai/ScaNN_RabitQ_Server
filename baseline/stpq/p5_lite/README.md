# P5-Lite: base-only shared-prefix selection

Experimental code only; production kernels and historical outputs are read-only.
The selector reads `SELECTOR_INPUTS.json`, not the reference pool or formal results.
It uses probe-local exact FP32 Top10 and one prefix scan, then performs integer
storage allocation. It never builds candidate quantizers to choose a cut.

Run with `/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.<module>`.
Set `PYTHONDONTWRITEBYTECODE=1`, `STPQ_P5_RUN`, and a dynamically selected idle
GPU UUID in `CUDA_VISIBLE_DEVICES`. Each worker writes to its own dataset folder.
Large inputs are reused read-only; no persistent full indices are generated.

Disk cleanup is separate from experimental selection. The DEEP-96 cleanup has
an exact audited path list. Additional cache deletion requires user approval.

The completed run records the user-authorized deletion of old semantic-dedup
caches separately from DEEP-96 cleanup. Never invoke cleanup or one-time
recovery modules during a normal experiment reproduction.

Historical curve reuse requires matching **template bits, dimensions, backend,
bias mode, and actual storage**, not dimensions alone. GIST native squared-L2
scores are converted to inner products before merging zero vectors. Both
recovered implementation mistakes have preserved attempts and fresh retests.

`analyze`, `diagnostic_summary`, `plot`, and `audit` are post-selection tools.
They may read formal results; none is imported by the selector. The existing native exporter includes encoding. A separate preparation-only
wrapper calls the same sampling/fit/predict interfaces without quantization.
Pure partition and PCA times are independently measured; reported full-build
component sums are not presented as a single end-to-end measurement.
