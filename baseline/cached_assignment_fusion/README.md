# Cached assignment fusion (opt-in experiment)

- `fused.py`: changes only `assign`, inheriting the accepted center-update fusions and solve batching.
- `ops.cu`: one 256-thread block per sample, updates changed loss entries and reduces over all centers in the same kernel. Unchanged entries come from the full cache. FP32 operation order, NaN/Inf handling, and smallest-ID tie breaking match the reference.
- `run.py`: smoke, full-size per-iteration numerical audit, detached formal queue, independent CUPTI samples.
- `PROTOCOL.md`: explicit user-approved performance scope.

The full N×K cache remains. GPU inverse-map/output allocation is timed. GEMM tiles/shapes stay unchanged.
No production default is switched by this adapter. Formal times never include numerical comparison or profiler sampling.

Environment: `/home/lwx/.conda/envs/TCR`, V100 SM70, CUDA_HOME pointing to that prefix.
Use `python -m baseline.cached_assignment_fusion.run smoke` for correctness gates.
The archived queue was started with `python -m baseline.cached_assignment_fusion.run queue --gpu 5`;
existing outputs are protected against overwriting. The concrete job order and results are in
`V100/index_build_optimization/20261201_cached_assignment_fusion/PROGRESS.json`.
Full vectors/labels and profiler traces stay under `.cache/center_update_profile/20261201_cached_assignment_fusion/`.
