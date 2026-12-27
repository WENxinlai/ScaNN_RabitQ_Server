# SphereDedup P8

In the approved /home/lwx main checkout, use TCR with the original P7.6 cache, native shared libraries, P3-B sources and the separate cuvs_env appendix environment. The delivery run is run_20261226_01. Its data manifests and protocol are read-only inputs for exact repeats. No default production module imports P8.

```bash
cd /home/lwx
P8_RUN=run_20261226_02 bash baseline/stpq/p8_system/run.sh all
bash baseline/stpq/p8_system/run.sh redraw
```

Choose an unused run ID for a new repetition. Repeat the first command with the same ID to resume on the assigned device UUIDs. Workers are pinned, skip completed tasks and validate checkpoint hashes. Stages in order are repeat, preflight, build, seal, diagnostics, evaluate, aux, deep, dedup, report, audit. The original registration used freeze at the parent revision. The replay entry validates its immutable source hashes and registers the same inputs under the new revision. Only the evaluation process reads formal arrays after sealing. Evaluation checkpoints require the local cache under .cache/stpq/p8_system. The second command uses only result CSVs and produces figures and TeX fragments for the delivered run. Set P8_RUN to redraw a different run. The full experiment requires all dependencies and the original hardware. Fresh partitions and times may vary.

The experimental Python entry is engine.build(x, input_manifest, hardware_model, fold_parameters, path='F'). Prepare the extensions and pass a normalized GPU FP32 base. F uses spherical b3, Q uses native partitioning plus V2, P75 uses native partitioning plus the old upper-budget selector, and N builds the external baseline. S uses evaluate.restore and formal.make with the Q widths. No online selector. Deployment may discard the returned build context after extracting the ready index. Only the evaluation harness retains input, diagnostic and replay state. The archived appendix and evaluation scripts are never imported by the construction worker.
