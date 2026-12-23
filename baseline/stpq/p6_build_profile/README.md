# P6 build profiling

Run from /home/lwx on main. Use TCR Python with the frozen native libraries listed in BUILD_COMMAND.json. No command below edits the historical kernels. The recorded run is run_20261222_01. Its small results suffice for regenerating the tables and plots without a GPU.

```bash
export STPQ_P6_RUN=run_20261222_01
p6_python=/home/lwx/.conda/envs/TCR/bin/python
"$p6_python" -B -m baseline.stpq.p6_build_profile.analyze
"$p6_python" -B -m baseline.stpq.p6_build_profile.report
"$p6_python" -B -m baseline.stpq.p6_build_profile.plot
```

For a fresh run choose an unused STPQ_P6_RUN, create a logs directory under V100/stpq/p6_build_profile/$STPQ_P6_RUN and a cache under .cache/stpq/p6_build_profile/$STPQ_P6_RUN. Keep both separate from the archived run. The preflight and approval apply only to the unchanged protocol. For every stage below wait for its completion files, check logs and GPU ownership before proceeding. The launcher detaches jobs and skips occupied devices. If any stage is pending, resume it after its assigned device becomes idle.

```bash
"$p6_python" -B -m baseline.stpq.p6_build_profile.preflight
"$p6_python" -B -m baseline.stpq.p6_build_profile.compile
"$p6_python" -B -m baseline.stpq.p6_build_profile.launch smoke
"$p6_python" -B -m baseline.stpq.p6_build_profile.launch all
"$p6_python" -B -m baseline.stpq.p6_build_profile.launch profile
"$p6_python" -B -m baseline.stpq.p6_build_profile.timeline
"$p6_python" -B -m baseline.stpq.p6_build_profile.extract
"$p6_python" -B -m baseline.stpq.p6_build_profile.nvtx
"$p6_python" -B -m baseline.stpq.p6_build_profile.launch_checks
```

For the archived incident only, GIST B failed warm-up. On the original free GPU UUID in GIST/ENVIRONMENT_formal.json set CUDA_VISIBLE_DEVICES to that UUID, OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 4. Run the following modules serially. The first two preceded the supplemental checks and the last two followed them. repair_gist repeats B and starts GIST profile. gist_peak isolates the memory sampler in a fresh process. Do not use the initial partial GIST B samples in comparisons.

```bash
"$p6_python" -B -m baseline.stpq.p6_build_profile.check_gist
"$p6_python" -B -m baseline.stpq.p6_build_profile.repair_gist
"$p6_python" -B -m baseline.stpq.p6_build_profile.check_fresh
"$p6_python" -B -m baseline.stpq.p6_build_profile.gist_peak
```

analyze reads the replacement GIST B and isolated memory files for this run. audit is a server-side verification of this specific run including its start manifest, measurement source snapshot, GPU release record, frozen inputs and the untracked trace binaries. The full preflight manifest stays on this server. Read AUDIT.json for the published checks. Raw Nsight files remain in the run cache. KERNELS.csv, NVTX_SUMMARY.csv and CUDA_API.csv preserve kernel/API totals and counts independent of profiler availability. Timestamped console logs and failed attempts remain under logs locally. The original run's transient Python modules may print compiler progress during validation, outside measurement.
