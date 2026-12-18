# STPQ P1 method validation

This isolated experiment extends read-only production kernels. It does not modify frozen implementations or historical results. `V100/stpq/p1_method_validation/EXPERIMENT_LOCK.json` records the confirmed protocol and must not be overwritten.

Environment: `/home/lwx/.conda/envs/TCR/bin/python`, PyTorch 2.6.0/CUDA 12.4, V100 `sm_70`, TF32 and FP16 reduced-precision reduction disabled.

## Execution

From `/home/lwx`, use `python -m baseline.stpq.p1_method_validation.launch KIND [DATASET]` with the exact interpreter above. The launcher checks idle NVML devices, reserves live worker UUIDs, detaches with `start_new_session=True`, and records PID/UUID/log. `worker.py` samples process GPU memory. Formal timing rechecks exclusive ownership before every slot.

- `smoke`: packed CUDA numerical tests and self-exclusion.
- `formal LAION|COHERE|GIST`: independent offline checks, CUDA main points, interleaved timings, and the confirmed Cohere/GIST curves.
- `attribution`: original 16-point LAION factorial and fixed-candidate replay.
- `clean_bias`: supplementary stage-isolated bias control; complete final compensation is held fixed while toggling Stage-1 bias. This avoids misinterpreting a broken head/delta cancellation as an independent stage effect.
- `calibrate LAION|COHERE|GIST|OPENAI|DEEP`: base-only candidate selection, nested pseudo queries, seed stability, self-excluded exact neighbors, native RMSE reference, calibration timing. A file-access guard rejects formal test/query/GT/quality files.
- `oracle DATASET`: only after that dataset's `SELECTION_LOCK` exists. Tests the locked oracle union. Historical deployed shapes dispatch to their production kernel; other shapes use the experimental generic extension. Earlier generic-only measurements are preserved under `generic_oracle_reference/`.
- `diagnostics DATASET`: same-routing packed vs. predecoded Stage-1 counterfactual, which changes both loading and decoding and is not a pure instruction cost.
- `decode_cost DATASET`: standalone full-index decode to global FP16 memory, not production query latency.
- `rmse_ci`: paired query-bootstrap confidence intervals for key neighbor errors.

After all workers finish, run `lodo_lock` (isolated base-only size selection), `statistics`, `plot`, `report`, and `audit` as Python modules. The LODO rule itself was fixed in the initial protocol before any formal query read. Its process only reads base-calibration summaries.

## Correctness and scope

`data.py` reuses the frozen residual second-moment PCA and bit-packing/41-rho quantizer; it records input hashes and never uses original FP32 vectors for retrieval reranking. `evaluate.py` uses original FP32 vectors only as error/ground-truth references. GIST zero vectors follow the existing mapping convention. DEEP's native cuVS index pads 96D to 128D; the read-only native error estimator pads queries/centers to the inventoried rotation dimension.

All formal queries are GPU resident. CPU staging in the oracle benchmark occurs before warmup and is excluded from the timer; each timed call uses a complete GPU-resident index. Wall-clock results use 10 interleaved group means (3 calls each), median/IQR; CUDA-event stage breakdowns are collected separately. All failures, nonpassing configurations and measured curves are retained.

The generic runtime-width kernel is not identical in optimization level to the historical shape-specialized kernel. The reported two/three-segment speed comparison establishes deployment performance for these implementations, not a universal speed theorem about the number of segments.

Large raw vectors/indices and compiled extensions remain in `.cache/` and are not committed. Small per-query hit/error arrays are included for paired bootstrap reproducibility.

For a complete independent rerun, set `STPQ_P1_OUTPUT` and `STPQ_P1_CACHE` to new empty directories, then run `run_all.sh`. The orchestrator resumes valid completed stages, waits for idle GPUs, and retries a failed worker at most twice before requiring diagnosis. Never point an independent rerun at archived completed results.
