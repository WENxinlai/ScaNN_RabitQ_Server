# Fresh deployed-v3 pure quantization benchmark

The GPU queue must be run with host GPU access, from `/home/lwx`, using TCR:

```bash
/home/lwx/.conda/envs/TCR/bin/python -B -u -m baseline.stpq.pure_quant_comparison_v3.queue
```

The recorded run was detached with `subprocess.Popen(start_new_session=True,
stdin=DEVNULL)`; see result `LAUNCH.json` and `QUEUE.log`. The queue uses GPU6's
UUID, waits for an idle V100 and stops only its own process on detected foreign
GPU activity. Completed jobs are not repeated. Do not rerun into an archived
result directory; create a new isolated version for another measurement.

After all jobs finish, CPU aggregation/plotting and audit:

```bash
/home/lwx/.conda/envs/TCR/bin/python -B -m baseline.stpq.pure_quant_comparison_v3.report
/home/lwx/.conda/envs/TCR/bin/python -B -m baseline.stpq.pure_quant_comparison_v3.audit
```

Read `PROTOCOL.md` for timing definitions and the distinction between the
frozen deployed configurations and fresh unconstrained allocator recommendations.
Native/PQ/FP16 implementations and v3 quantizer primitives are imported read-only
from their archived modules; the new builder never restores model caches.

`runs/*/*/TRIALS.csv` contains all three formal builds, `ERROR_BLOCKS_*` the
FP64 SSE/count records, `INVENTORY.csv` actual unique storage pointers,
`NVML_SAMPLES.csv` external raw samples and `BUILD_AUDIT_*` fresh-model evidence.
No original dataset, index cache, packed full index, or query array is published.
