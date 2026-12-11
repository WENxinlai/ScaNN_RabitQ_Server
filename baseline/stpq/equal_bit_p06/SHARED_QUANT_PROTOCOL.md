# User-authorized shared-GPU quantization phase

The user explicitly allowed testing quantization RMSE on a GPU with other compute
processes, provided memory is checked and only our own task is stopped on shortage.
This overrides the previous idle-only rule for pure quantization/storage, NOT for
the pending recall checks. No QPS or process-peak comparison is introduced.

Measurement code (`common.py`, `codec.py`, `worker.py`, `retrieval.py`) is unchanged.
The new worker calls the same Context/evaluate functions, but returns before recall.
Completed LAION files remain unchanged. Cohere/GIST full-pair grids, matched
ablations and beta16 checks proceed serially in independent processes.

Admission: V100 with at least 22 GiB reported free. PyTorch allocator fraction 0.5
on the 32 GiB card (16 GiB ceiling; CUDA context allocations are additional).
External monitor samples every second, recording global free memory and per-PID
memory. If free memory falls below 4 GiB, terminate only our worker process group.
An allocator OOM exits only our worker and is recorded as a memory-limited attempt.
No foreign PID is killed, reprioritized, or modified. This does not promise zero
slowdown to co-tenants. No hardware arithmetic/numerical setting is changed.

GPU unit tests precede the run. Configurations already completed before a memory
stop can be reused after checking exact parameters, measurement/input hashes,
inventory bytes and raw SSE reconstruction. Unfinished configurations are rebuilt;
the full pair set is never reduced. Store per-record execution mode/job PID.

`QUANT_COMPLETE.json` records quantization completion separately from `COMPLETE.json`
(which requires the original recall phase). Root AUDIT status remains
`quantization_complete_recall_pending` until pending checks finish. REPORT explicitly
marks unmeasured recalls and does not infer P1 from RMSE alone. Pure-phase results
may be committed with that status. A subsequent idle-only queue can finish the
already-authorized recalls without repeating the quantization grid.
