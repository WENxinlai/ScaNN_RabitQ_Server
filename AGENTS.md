# Project maintenance instructions

## Context and scope

- Read `PROJECT_MEMORY.md` before research analysis or code changes in this project.
- The primary implementation is the root-level `scann_indexing.py`, `gemini_quantize.py`, and `integration_copy.py`; plotting is in `draw/`, baseline runners in `baseline/`, and current experiment results in `V100/`.
- Current GPU baselines use cuVS: IVF-Flat, IVF-PQ (`pq_bits=8`), and IVF-RaBitQ. Google ScaNN is a separate official implementation. Existing Faiss scripts are not the current main comparison.
- Preserve the dataset/cache mapping documented in the memory file. Do not upload original datasets, `.pt` index caches, unrelated home-directory files, or the full `cuvs_rabitq/` tree.
- Figure outputs: generate PNG only, without PDF copies. For QPS–recall presentation plots, use axis labels `recall@10` and `QPS`, legend label `Ours`, and omit faint raw-point scatter. Preserve existing historical figures when making a new version.

## Git workflow requested by the user

- Before starting new performance evaluations, present the workload, metric/ground truth, timing boundaries, and search-parameter sweep for explicit user confirmation. This requirement was added on 2026-09-12; earlier pilot authorization does not authorize revised benchmarks. Current comparison scope is Ours versus CAGRA and GGNN. Read-only diagnosis and documentation may proceed while confirmation is pending.

- Remote repository: `https://github.com/WENxinlai/ScaNN_RabitQ_Server.git`.
- For each completed task that changes core code, plotting, baseline runners, experiment results, or project documentation, run checks appropriate to the change and create a Git commit. Include the purpose and validation in the commit message.
- Review the diff and stage only files belonging to the task. Preserve other in-progress work and do not commit it implicitly.
- Push completed commits to the configured upstream. The user has authorized this recurring synchronization workflow; do not ask for routine confirmation again. Required sandbox approval and authentication still apply.
- If authentication or network access blocks a push, keep the local commit and report the commit hash plus the unsynchronized state accurately.
- Never force push, rewrite published history, or discard uncommitted changes without explicit authorization.
- Keep `PROJECT_MEMORY.md` current when implementation behavior, experimental conclusions, or important user decisions change. Distinguish observed results from untested hypotheses.

## Paper worktree (2026-11-29)

- Paper edits and commits belong to `/home/lwx/.worktrees/paper-writing` on `paper-writing`; `/home/lwx` stays on `main` for implementation and experiments. Do not switch the original directory to the paper branch.
- Preserve the original directory's uncommitted implementation and result files. The paper worktree contains committed code snapshots, not all current implementation changes; check the evidence paths and source fingerprints in `paper_analysis/Official_VLDB_Template/METHOD_NOTES.md` before describing implementation behavior.
- Compile the manuscript from `paper_analysis/Official_VLDB_Template/main.tex`; edit the complete Method in `paper_analysis/Official_VLDB_Template/gpu_scann_method.tex`. Keep generated build files, downloaded papers, datasets and index caches out of Git.
