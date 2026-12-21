# Reproduction commands

Interpreter: `/home/lwx/.conda/envs/TCR/bin/python`; working directory: `/home/lwx`.
Use a **new** `STPQ_P3_OUTPUT` directory for an independent rerun. Existing result
directories must not be overwritten. The launcher checks NVML and live-worker
reservations and detaches into a new session.

```bash
export PYTHONDONTWRITEBYTECODE=1
export STPQ_P3_OUTPUT=/home/lwx/V100/stpq/p3_template_tradeoff/NEW_RUN_ID
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p3_template_tradeoff.protocol
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p3_template_tradeoff.launch smoke
# Wait until SMOKE.json reports PASS, then:
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p3_template_tradeoff.launch run
# Wait until COMPLETE.json exists and the GPU worker has exited, then:
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p3_template_tradeoff.analyze
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p3_template_tradeoff.plot
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p3_template_tradeoff.cross_dataset
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p3_template_tradeoff.inventory
# Independent, untimed NVML query-memory diagnosis on an idle card:
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p3_template_tradeoff.launch process_memory
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p3_template_tradeoff.launch reference_smoke
```

For separately approved supplementary data, set `STPQ_P3_OUTPUT` to
`NEW_RUN_ID/OPENAI` or `NEW_RUN_ID/DEEP`, run `supplement_protocol OPENAI|DEEP`,
then `launch supplement`. This worker performs its own shape smoke test before
construction and timing. After completion run `supplement_report` with the same
output environment. Also run `launch reference_smoke` for each supplementary
dataset. Finally restore `STPQ_P3_OUTPUT=NEW_RUN_ID`, run `finalize`, then `audit`.
`launch memory_diagnostics` separately records supplemental query workspace peaks;
it does not produce or replace formal QPS measurements.

The independent synthetic reference exhaustively enumerates all local candidates
and checks Top-R membership and final IDs. Near-equal scores can exchange positions
within Top-R because FP32 accumulation orders differ; these permutations and their
score differences are recorded separately, not treated as lost candidates.

The main LAION worker supports timing checkpoints. A resumed worker must use its
original GPU; verified quality records and completed timing groups are retained.
Compact indices are deterministically reconstructed because no large index cache
is written. Failed startup and recovery logs are retained separately. No command
terminates another user's process.
