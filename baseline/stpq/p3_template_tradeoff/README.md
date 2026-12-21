# STPQ P3 template/storage tradeoff

All scripts and experimental CUDA extensions are isolated here. Historical P2
code is copied and minimally extended; frozen production B3 is imported read-only.
No allocator training or production change is part of this experiment.

Run with `/home/lwx/.conda/envs/TCR/bin/python` from `/home/lwx`:

```
python -m baseline.stpq.p3_template_tradeoff.protocol
python -m baseline.stpq.p3_template_tradeoff.launch smoke
# Only after SMOKE.json PASS:
python -m baseline.stpq.p3_template_tradeoff.launch run
python -m baseline.stpq.p3_template_tradeoff.inventory
```

Set `STPQ_P3_OUTPUT` to a new empty run directory for independent runs. Never
overwrite an existing lock. `launch` detaches the worker and records its PID,
GPU UUID and unique log. Timing checks for foreign GPU processes before and
after every group and stops our worker if exclusive ownership is lost.

L/D use compact 8-bit heads decoded inside WMMA shared memory, up to 512D.
The 4-bit tail is unpacked only for selected candidates. Dropped coordinates
are absent from scores; the historical query-independent residual bias is
retained. A permits R=256 and zero-length far tails. Actual storage accounting
deduplicates aliases, including unused scale aliases for empty segments.

Formal paths reuse FP16 head scores and add FP32 tail products and FP16 delta
bias (mode 0); offline full-FP32 reconstruction is reported separately. Original
base vectors are used solely for construction and error/reference evaluation.
Index CPU staging, if needed, occurs before warmup and is excluded from timing.
All timed calls have the complete compact index resident on the GPU.

GPU curves retain failures and all legal points. Independent paired winners
are chosen only after the exploratory curves are saved and hashed. No QPS
is reused from historical measurements. Large index and compiler artifacts
are not committed. The task-specific request includes both PNG and PDF figures.
