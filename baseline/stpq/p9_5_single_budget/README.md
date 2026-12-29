# P9.5 single-budget SMQ

See smq.py and the run directory ALGORITHM.md for the CUDA entry and example. Inputs, baseline references and permitted measurements are in PROTOCOL.md and LOCK.json. This directory uses the original TCR installation, read-only P8.5 states in /tmp/lwx_p85_20261227_01 and the original P7 encoder binary. No part of the algorithm builds a RaBitQ reference. The benchmark separately measures N.

From /home/lwx on main, verify arithmetic and reproduce or resume the approved run with

```bash
a=baseline/stpq/p9_5_single_budget
bash "$a/run.sh" test_budget
DEV_A=7 DEV_B=6 bash "$a/resume.sh"
```

On an intact completed archive the second command only verifies checksums. Do not switch assigned GPUs within a comparison. An independent repetition needs a new P95_RUN, unused exclusive GPUs, original cached states, and confirmation under the repository guidelines. Do not overwrite old locks. The first run used a newly compiled P5 shared prefix and reused copies of the other four P8.5 JIT build directories in the new temporary root. The runner can JIT them afresh. No timing includes initial compilation.

For a CPU-only redraw from archived CSV files run

```bash
bash baseline/stpq/p9_5_single_budget/run.sh report
```

The source of each figure is recorded in the report. The Docker-free host-specific launch script sets the TCR path, compilation cache paths and CPU thread limits. Each base worker receives a UUID and verifies the exclusivity guard before and after the measured windows. The selector only sees the sanitized workload. A separate evaluator opens test arrays after the entire base-stage lock has been sealed. Results are archived under V100/stpq/p9_5_single_budget/run_20261229_01. Raw checkpoints are keyed by dataset, seed and phase. Temporary GPU snapshots and compiling artifacts remain outside Git.
