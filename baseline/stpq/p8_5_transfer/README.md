# P8.5 reproduction

Use the existing P8 checkout, TCR, individual cuVS wrapper and original data caches. No new production kernel. Set an unused run ID for a fresh run, keep the same ID to resume on the recorded UUIDs. The default is the delivery archive. Runtime files are in /tmp/lwx_p85_<date>_<id>. Keep the small state snapshots and hit arrays there to re-evaluate or re-audit. A fresh run requires explicit authorization per repository instructions.

```bash
cd /home/lwx
P85_RUN=run_20261227_02 bash baseline/stpq/p8_5_transfer/reproduce.sh
bash baseline/stpq/p8_5_transfer/run.sh plot
```

Use reproduce.sh for this run. The original run.sh all lacks the memory-bounded upload adapter. Stages are init, dev, decide, build, index, evaluate, report and audit. The last plotting command reads only CSVs. The report also runs the history-only collector. The CPU coordinator creates immutable decision and index locks. No construction subprocess imports the formal evaluation module. Only the independent evaluator can use test arrays. The P8 selector, encoder and query methods remain importable directly from p8_system, without any new default.

Dev checks the archived input, generates fresh X and Y states with exactly the same initial IDs, and runs the review at most once per state. In a clean extension cache the first development call can include lazy compilation. Three development trials per arm use the median. Separate complete warmups precede all formal builds. All paired benchmarks require one idle V100 per active split and at least 2 GiB spare temporary disk. No profiler or compilation cost is intentionally included in the formal samples. The historical archive must be byte-identical to 4c7eea30.

If an external session is interrupted, inspect the per-stage logs and running UUIDs first. A completed checkpoint is never replaced. A resumed worker checks hashed inputs and skips completed trials. Keep failed attempts and their timestamps. Only one launcher should own a run ID at once.

The formal launcher uses a process-local huge-page opt-out and a 4096-row upload adapter after host memory contention in the first attempt. IO_LOCK freezes this change before timing. It retains the exact normalized input digest and the base-only file audit. No host settings or production files change. Stage-specific recovery uses resume.sh build, run.sh index, resume.sh evaluate. Check the pinned devices first.

The original P8 replay states must remain available in the cache locations recorded in its build and native manifests. Their hashes are verified by the evaluator. The delivery-specific INTERPRETATION.md, RECOVERY.md and UPLOAD_ATTEMPTS.csv are annotations for this run only. They are not copied into a new run. The generated tables and plots do not depend on those annotations. On a clone without cached per-query arrays, use the plot stage to regenerate the figures. A full numerical audit requires the original local cache.
