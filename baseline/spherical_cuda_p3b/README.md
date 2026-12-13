# P3-B hybrid spherical partition

Read PROTOCOL.md before running. Entry setup_queue.py runs sanitizer checks,
base-only batch selection, independent timeline capture and the 24-job queue.
Existing results are not overwritten; remeasurement requires a new result path.
api.py owns score buffers and two-stream dependency events; ops.cu keeps explicit
FP16-input/FP32-accumulation cuBLAS plus float4 argmax and P3-A CUDA update logic.
trainer.py retains the same initial sampling, unused reference-builder setup and
GPU-only iteration bookkeeping, avoiding unrelated speedup confounders.

Stream protocol: default-stream initialization -> GEMM stream; each GEMM waits
for prior slot consumption, then signals ready; reducer waits ready and signals
consumed. Default stream joins both before update, tensor destruction or reuse.
No host synchronization inside the 20 iterations. Formal timings and CUDA
instrumentation are separate. Unit tests and sanitizer results support safety;
no finite test is described as a proof against all possible hardware faults.
