# P7.5 split selection and rebuild audit

Run from the repository root on the TCR host with a fresh ID. The archived P7 output and local inputs, including the checked encoder, must be present. The driver does not install dependencies or remove caches.

```bash
P75_RUN=run_20261226_02 bash baseline/stpq/p7_5_auto_split/run.sh
```

The driver requires seven separate V100 UUIDs over the course of the run. It pins a partition to a card at first use, waits on busy devices, and checks other GPU clients. Resume with the same ID after an interrupted worker exits. Do not run two drivers on one ID. The driver stops on an existing final audit. Choice seals, complete trial seals, curve files and hits are checkpoints. If interrupted inside an unsealed trial, resume at the trial boundary. A partial write or an unmatched digest must be investigated before continuing.

- `archive` checks P7 provenance. `common` seals the new protocol. `rules` tests arithmetic and interpolation. `gpu` only loads the allowed data for selection. `train` selects from held-out base traces, with all three LAION splits in one fold. `control` checks P7 behavior under controlled perturbations. `select75` measures A, B, full width and P7. `seal` commits the fixed choices locally before any test loader runs. `ablate` uses the base traces for diagnostic variants.
- `rebuild` measures the native, automatic and matched manual builds. `formal75` checks test inputs, extends the P7 pool and independently retests the locked points. It reconstructs each automatic build from the exact trial snapshot and checks every tensor digest before timing. A repeated reconstruction for evaluation is outside the build clock. After freezing the main pool, supplement.py isolates up to two missing diagnostic shapes per partition by occurrence in base-only ablations. It does not modify the reference or the evaluation of the selected indexes. The original run needed one versioned file access fix before any test read. `recover.py` documents this one-off migration and is not part of the driver.
- `results`, `insights`, `extra`, `diagnostic`, `ranking`, `state_analysis`, `plots`, `report` and `audit` process locked records only. The archived files include strict hit digests. Per-query arrays and rebuild snapshots remain in the matching local cache under `.cache/stpq/p7_5_auto_split`. The diagnostic reconstruction of joint strata uses CPU FP32 reductions, checked against frozen samples. It never modifies the selector.
- The final audit checks all artifact signatures, including P7. `audit --partial` can be used after all paired retests finish while waiting for the last rebuild curves. It never writes a success record. No timing result is passed to selection. See the run's PROTOCOL.md for scope and METHOD.md for formulas.
