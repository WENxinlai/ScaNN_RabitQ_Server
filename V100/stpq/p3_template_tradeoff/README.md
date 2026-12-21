# P3 template tradeoff results

Completed run: [run_20261221_01/REPORT.md](run_20261221_01/REPORT.md).

The run contains 601 LAION, 338 OpenAI-ArXiv and 24 DEEP measured curve
points, plus independent paired retesting of 27 locked LAION winners.
All measured failures are retained. The final evidence audit passed 3,742
checks. Method-quality failures are separate from execution correctness.

Main figures are in `run_20261221_01/figures/`; supplementary curves are in
`run_20261221_01/OPENAI/figures/` and `run_20261221_01/DEEP/figures/`.
Both PNG and PDF are included as explicitly requested for this P3 study.

See `COMMANDS.md`, `DATA_DICTIONARY.md`, `AUDIT.json`, and the immutable
experiment/winner locks within the run for reproduction and evidence.
Compiled extensions and local caches are excluded from Git. Historical
production files, results, and unrelated worktree modifications are preserved.
