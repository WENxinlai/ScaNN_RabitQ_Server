# Reproduction / resume commands

Use TCR Python, `PYTHONDONTWRITEBYTECODE=1`, and a new `STPQ_P5_RUN` for a new experiment.
The preflight/protocol commands refuse to overwrite existing locks.
All launches are detached, own a per-device lock, and choose an idle V100 UUID.
Do not run the cleanup modules again as part of reproduction.

```bash
cd /home/lwx
export PYTHONDONTWRITEBYTECODE=1
export STPQ_P5_RUN=run_20261222_01
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.launch smoke
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.launch calibrate --dataset DEEP256
# Repeat calibrate for all seven datasets; wait for each SELECTION_LOCK.
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.seal
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.launch validate_calibration --dataset DEEP256
# Repeat independent diagnostics for each dataset, then launch formal work.
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.launch worker --dataset DEEP256
# Once formal worker releases its GPU, run same-device paired build costs.
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.launch cost --dataset DEEP256
# Independent preparation diagnostic; compilation excludes historical mutations.
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.compile_partition_cost
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.launch partition_cost --dataset DEEP256
# Repeat pure preparation for each selected dataset on its original timing GPU.
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.launch strict_gt_audit
# After all workers complete:
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.analyze
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.plot
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p5_lite.audit
```

Formal workers resume completed raw timing groups and require their original GPU UUID.
The aggregate selector lock must exist before any formal query/GT loader is called.
Dataset list: DEEP256, DBPEDIA, COHERE, GIST, LAION_S100, LAION_S101, LAION_S102.

One-time recovery scripts (`recover_history`, `recover_native_zero`) preserve
invalid attempts and are **not** normal rerun steps. Final statistics exclude
the preserved invalid native/identity records, not failed method configurations.
LAION rejection remains part of the final method result.
