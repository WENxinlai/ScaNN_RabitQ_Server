# Approved figure refresh

User excluded SIFT because it is not high-dimensional, and requested that the
main quality figure update only the full-training curve, with half-training
quality in a separate table. This refresh covers LAION and GIST, the remaining
high-dimensional datasets in the supplied figures. No Cohere comparison data
are invented or transplanted from a different scanner protocol.

Reuse P3-B b3 trial2 (third formal build) centers/labels for frac1/.5. No training,
no new build timing, no QPS measurement. Verify base/query/GT/partition/source
SHA256. Use exactly baseline.partition_opt.bench_partition.evaluate, the original
figure's shared full-dimensional FP16 K-tiled scanner and FP32 inner-product
routing. Budget32/48/64/96, LAION Q1000/10000, GIST Q1000:24 quality points total.
Keep GIST zero-vector behavior identical to that original scanner.

Plot only frac1 new Ours and the four original comparison curves, with strict
observed recall(max)/scan-count(min) Pareto frontier. Keep all observations in
CSV, no smoothing or numerical interpolation. Label Ours20iterations instead of
old up-to100iterations. Half quality gets a separate table.

Time plot uses P3-B's three raw build times, mean and sample SD, replacing only
Ours frac1/.5. All baseline means/SD remain unchanged. These are historical runs,
not new same-day builds. Quality curves and time bars have distinct archived
baseline configurations (e.g. Full ScaNN curve vs CG3 time bar), which remain
explicit; never claim every quality/time point belongs to one matched run.

New files only in baseline/spherical_cuda_p3b_refresh and
V100/spherical_cuda_p3b_refresh. Original P3-B and historical figures protected.
GPU6 exclusive detached serial quality queue; release when done. PNG only.
