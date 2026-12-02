# T2I assignment layout v2 — approved 2026-12-02

用户已确认本轮四配置与同期普通KMeans参照。

- T2I normalized FP32 1M×200, K=2000, fixed actual seed100 initial centers,
  T=.1, max100/tol1e-5, unchanged empty-cluster behavior and final reassignment.
- Single idle V100 (GPU5); independent serial processes. Four anisotropic paths:
  current; store2d (2D loss writes + original min); warp (128 threads, four rows,
  one warp per row, cache update + argmin); hybrid (warp only if all centers
  changed, otherwise store2d). GEMM tile4096 and width unchanged; complete loss
  cache; fused center updates + solve256; refresh20 or migrated>N/8 unchanged.
- Each path and controlled ordinary KMeans: three fresh full partitions;
  reverse order for repeat1. Record mean/sample SD/median and active/reserved peak.
- Wall clock includes all precomputation, dynamic workspace, all iterations,
  final reassignment, inverted-list sort and synchronization. Excludes IO,
  normalization, initial H2D, JIT, correctness audits. No RaBitQ or queries.
- Before timing: each new path vs current, 1M, up to100 iterations checking
  labels/losses/centers/Gram/vector/weight exactly. Hash final outputs and shifts.
  Ordinary native atomic accumulation may differ between repeats and is not
  required to equal the anisotropic reference.
- Separate CUPTI trace at iterations1/21/50/100 for each anisotropic path;
  actual kernel time, never added to formal timing. Track GPU occupancy by PID
  for contamination (not a hardware occupancy counter). Stop if foreign process.
- Keep all results. No default production switch until evidence evaluated.

Run `python -m baseline.assignment_layout_v2.run smoke`, then detached
`python -m baseline.assignment_layout_v2.run queue --gpu 5` in TCR env.
Results: `V100/index_build_optimization/20261202_assignment_layout_v2/`.
Large traces/outputs/source snapshots: `.cache/center_update_profile/20261202_assignment_layout_v2/`.
