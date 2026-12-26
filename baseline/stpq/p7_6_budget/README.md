# STPQ P7.6

This is an opt-in experiment. The default production builder and search stay unchanged. Use `adapter.candidate(context, hardware, parameters, b0, bmax, version='V2')` with a fresh P7 base context, the archived hardware table and the caller's frozen B parameters. Use `version='V0'` for P7.5 at 120%. Provide byte counts as integers. Reject means no index was built. Do not use a timed-out or incomplete tier as rejection.

## Reproduction

The reference host needs the existing local P4–P7.5 inputs, exact archived hits, the P7 encoder and P6 native libraries. Reproduction is pinned to the parent P7.5 tree at `c670b825d0db7c5c23c620b5739a4205c39031d2` with these two P7.6 directories available. Use a fresh checkout at that baseline without disturbing a working tree. Choose a new run ID. Do not use the sealed original ID for a new experiment.

```bash
cd /home/lwx
P76_RUN=run_20261226_02 bash baseline/stpq/p7_6_budget/run.sh
```

The launcher binds each split to an idle V100 UUID and checks exclusivity. It expects seven distinct available UUIDs over the run. Incomplete stages resume on their assigned devices. A completed measurement JSON is reused only for its original run and shape. Keep local state snapshots and hit caches until auditing finishes. A hash mismatch or failed stage stops the pipeline. Preserve error logs before a repair. A new selection rule requires new locks and a fresh run.

The initial development run detected a widening mismatch before any test access. The final code reapplies the original GEMM grouping when needed. It validates the fixed selector against serial replay. Discarded diagnostics and the disabled head carry are described in the report. The acceptance scripts and summaries here apply to the locked stage-2 path. Do not silently relabel early stops on different hardware as the same version.

## Artifact guide

The report and method live under `V100/stpq/p7_6_budget/run_20261226_01/`. The selection lock precedes all test loads. BUILD files include trial-specific state hashes. PAIRED files contain ten slots of three wall times per workpoint. Each fresh grid file is keyed by split, trial and shape. The local `.npz` files are outside Git. The initial lock, implementation lock and final audit pin the data and source. The inherited grid is for point discovery only. Independent speed ratios come exclusively from the new PAIRED files.
