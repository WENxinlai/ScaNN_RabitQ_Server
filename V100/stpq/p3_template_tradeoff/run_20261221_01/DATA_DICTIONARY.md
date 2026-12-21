# Measurement fields and scope

- `average_bits`: code payload bits per **original** dimension. Metadata is not
  hidden in this number; it is included in `resident_bytes` / `resident_mib`.
- `resident_bytes`: actual query-required index tensors/native buffers, deduplicated
  by storage. Query inputs, diagnostic copies, original FP32 construction vectors,
  compiler artifacts and allocator free pools are excluded. Native retained build
  scratch is separately inventoried and is not used to enlarge the frozen index
  budget denominator.
- `neighbor_rmse`, `random_rmse`: full-representation offline FP32 inner-product
  estimates, FP64 squared-error accumulation, frozen pairs. These are distinct from
  CUDA retrieval Recall. Bias uses stored FP16 head and delta scalars.
- `offline_recall` and `cuda_minus_offline_pp` in representation metadata refer to
  the **fixed main budget**, not every exploratory curve point.
- LAION `coverage` / `route_coverage` in each curve row are recomputed for that point.
  Supplementary curve files also retain main-point metadata; supplementary
  **per-budget** coverage, FP16 loss and quality flags are in `PER_POINT_QUALITY.csv`,
  backed by independent `POINT_DIAGNOSTICS.json` and per-query hit arrays.
- Raw `seconds` is one group mean: the wall-clock duration of three consecutive
  query calls between two GPU synchronizations, divided by three. This is the
  frozen P2 implementation. Ten forward/reverse group means are retained. Individual
  call timings are not fabricated from these means.
- `query_extra_torch_peak_bytes`: peak active PyTorch allocation minus active
  allocation immediately before the diagnostic query. It excludes non-Torch native
  allocations and is not the process's entire memory footprint.
- `PROCESS_QUERY_MEMORY`: an independent, untimed LAION main-point measurement.
  NVML samples process memory at requested 1 ms intervals. The actual maximum
  sampling gap is recorded. Sampling gives a lower bound; caching, retained pools
  and driver accounting can hide transient live allocations. A small NVML delta
  must **not** be interpreted as a small operator workspace. Native and Torch
  counters are reported separately, without substituting one for the other.
- `family=A_nonempty` excludes A1200. L800 is single-segment Uniform8; D750 has no
  4-bit middle segment. All L/D paths decode compact head codes inside shared
  memory. No full-database FP16 head is retained for timed retrieval.
- D-group discarded coordinates contribute no query-dependent residual dot
  product. The frozen query-independent beta definition still includes the
  center projection of residual error; its stored bytes are counted. This does
  not reconstruct the discarded vector coordinates.
- Empty-tail paths retain merge and delta-bias evaluation. Different R values
  were measured separately; no unproven equivalence was used to remove points.
- `TARGET_QPS`: exploratory fastest measured point reaching each target, without
  interpolation. `WINNER_LOCK` freezes the union before an independent rerun.
  Statistical decisions use paired rerun timings, with round-level paired
  bootstrap retaining both directions. Quality bootstrap resamples queries.
- Historical Cohere/GIST evidence has explicit source paths and hashes. It is
  not spliced into fresh LAION/OpenAI/DEEP timing series.
