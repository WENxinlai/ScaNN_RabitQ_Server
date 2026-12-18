# P2 allocation and execution validation

All writes are isolated to this source directory and `V100/stpq/p2_allocation_execution/`. Large vectors, partition/PCA artifacts and compilation outputs stay in the result directory's ignored `.cache/` subtree. Historical sources are imported read-only. TCR Python, CUDA sm_70, TF32 off and reduced FP16 accumulation off are required.

The user-approved protocol is `EXPERIMENT_LOCK.json` with its SHA256 sidecar. `protocol.py` generates a draft; it must not overwrite an existing lock. Fresh reruns require new `STPQ_P2_OUTPUT` and `STPQ_P2_CACHE` paths and an explicitly reviewed protocol. Do not rerun into archived results.

From `/home/lwx`, invoke modules with `/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p2_allocation_execution.MODULE`.

- `launch smoke`, `launch extended_smoke`: compact-code CUDA scoring, 7/8-bit tail, zero tail, self exclusion and numerical checks.
- `launch calibrate DATASET`: base-only A4 shortlist, sampled competitors plus exact neighbors, independent validation, three seeds and three statistical decision rules. No formal query/GT access is permitted.
- `launch a3 DATASET`: independently remeasure original and matched-pool A3 costs with cached PCA.
- `launch cost DATASET`: independently remeasure default A4-Hybrid and A4-Sample, each with its actual full-build limit and adaptive stopping; diagnostics are excluded from the timer. Separately measure a fresh PCA plus declared-candidate build.
- `lodo`: CPU-only strategy selection from other datasets' base calibration records, prior to oracle test reads.
- `launch oracle DATASET`: independent formal evaluation after selection locks; finite oracle is the locked P1 candidate union plus current candidates and declared deployment shapes.
- `launch budgets DATASET`: approved new budget grid with same-budget Full FP16 references, independent of A4 selection.
- `launch partition DATASET`: fresh partition-specific PCA and representation on native/spherical partitions, same-partition native error, GPU query timing, and fixed absolute-target curves.
- `orchestrate`: detached dependency queue; waits for idle GPUs and enforces per-comparison UUID affinity. Failed tasks remain visible for diagnosis. It never kills foreign processes.
- `statistics`, `supplementary`, `plot`, `report`, `audit`: post-lock analysis and artifact checks.

Formal timing uses paired forward/reverse rounds, two warmups and three synchronized calls per slot. CPU index staging for oracle comparisons is outside the timed GPU-resident query. Calibration timing on repeated base pseudo queries is labelled separately from formal test QPS. Original FP32 vectors are used only for construction and error/GT references, never candidate ranking or reranking.

A4 main rule is Bonferroni correction over three candidates and two looks. Point estimates and unadjusted upper bounds are separate ablations. All choices, rejections, failed gates and compile/runtime recoveries are retained. Low-dimensional fallback results never count as original dual-template successes.

The approved DEEP extension is locked separately in `LOW_DIM_FALLBACK_LOCK.json`. `launch fallback DEEP` executes group32 compact storage with transient GPU decoding included in timed queries. Query peak memory is measured in separate untimed probes so checkpoint reuse cannot produce a fictitious zero peak. `launch pairing DATASET` independently interleaves the baseline and fastest fixed-target point after the budget grid; it is a post-grid confirmation and cannot feed A4 selection.

Run final CPU processing in this order: `statistics`, `supplementary`, `plot`, `report`, then `audit` after all GPU workers exit. `RECOVERY_LOG.json` records numerical, serialization and scheduler fixes; failed logs and superseded metadata are retained in `attempts/`. Reported native empty-cluster limitations are not silently repaired by modifying cuVS.
