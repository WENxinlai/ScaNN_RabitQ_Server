# P4: fixed Mode A indices across memory budgets and dataset splits

Only this code directory and its new results are modified. Production kernels
and all P3 files are read-only. The isolated CUDA sources are derived from P3;
LAION B3 additionally uses the frozen production path. No allocator is trained.

Use `/home/lwx/.conda/envs/TCR/bin/python`, with `PYTHONDONTWRITEBYTECODE=1`.
The approved 1297-point grid is in the immutable experiment lock; approval is
recorded separately. All GPU launches dynamically check/reserve an idle V100
and detach with unique logs and PID records.

```
python -m baseline.stpq.p4_mode_a.preflight
python -m baseline.stpq.p4_mode_a.history
# DBpedia source extraction requires this run's isolated pyarrow target on PYTHONPATH.
python -m baseline.stpq.p4_mode_a.source
python -m baseline.stpq.p4_mode_a.launch reference_smoke
python -m baseline.stpq.p4_mode_a.launch prepare_data DEEP256
python -m baseline.stpq.p4_mode_a.launch worker DEEP256
# Repeat prepare_data / worker for DBPEDIA and LAION_S100, LAION_S101, LAION_S102.
python -m baseline.stpq.p4_mode_a.launch native_memory DEEP256
# Repeat native_memory for the other datasets; these are untimed diagnostics.
python -m baseline.stpq.p4_mode_a.source_diagnostics
python -m baseline.stpq.p4_mode_a.analyze
python -m baseline.stpq.p4_mode_a.plot
python -m baseline.stpq.p4_mode_a.split_robustness
python -m baseline.stpq.p4_mode_a.final_report
python -m baseline.stpq.p4_mode_a.audit
```

Use a new `STPQ_P4_RUN` for a new experiment; never change the existing lock.
Resumption verifies input hashes and retains every completed timing group.
Each dataset's formal comparison must resume on its original GPU UUID.
Large vectors, index construction intermediates and CUDA products are not
committed. DBpedia uses one disk FP32 memmap; parquet prefetch is capped at
three shards and extracted shards are removed only after hash verification.
No old DEEP-96 files were removed.
The downloader resumes verified shard checkpoints after network interruption;
HTTP/1.1 and retry-all-errors avoid the observed HTTP/2 stream failure. Its
recovery logs are retained. `finish` monitors detached workers and runs the
final diagnostics, figures, reports and audit after all five groups complete.
For the final two shards, the local proxy subsequently failed TLS to both
endpoints. `STPQ_P4_DIRECT_MIRROR=1` uses a direct public mirror transport for
the identical frozen revision, with the same mandatory official LFS SHA256.
The per-shard transport JSON records this recovery; no proxy service changed.

CUDA results and offline full-reconstruction error are distinct. Native query
index storage and its retained construction workspace are reported separately;
NVML sampled peaks are observations, not exact instantaneous allocator peaks.
All curves use real observations, with fixed-index versus cross-index selection
explicitly distinguished. PNG and PDF are both requested specifically for P4.
