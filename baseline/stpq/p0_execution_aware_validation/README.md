# Execution-aware STPQ P0

Independent offline validation. Frozen source/cache imports are read-only.
`protocol` locks all candidates before `engine.Context` reads query/GT arrays.
`run_all.sh` launches a detached scheduler; see result `STATUS.json` and logs.
No QPS measurement or production CUDA modification. PDF and PNG are generated
under the user's explicit override of the historical PNG-only convention.

The completed run has 4 uniform/mixed points, 18 PCA-prefix diagnostics and
18 fixed-STPQ-prefix points. All use full archived queries. `constrained_allocator`
is a separate CPU-only, file-allowlisted process (6,313 named and 695,240 integer
candidates). Failed attempts remain in `attempts/` and `logs/`.

Reproduction (TCR Python, `-B`, from `/home/lwx`):

1. `protocol` is a one-time operation and refuses to replace an existing lock.
2. Run `preflight --device cpu` and `constrained_allocator` separately before GPU
   workers. Do not overwrite the completed CPU result; its SHA-locked selection
   is the input for the quality workers.
3. `run_all.sh` starts the detached GPU scheduler, automatically choosing idle
   V100 UUIDs. Completed datasets/configurations are skipped. The scheduler stops
   only its own worker if another process appears, preserving results for resume.
4. `deployment_check` is the additional archived scoring-formula replay, requiring
   one independently checked idle V100 and `CUDA_VISIBLE_DEVICES` isolation.
5. After completion: run `analyze`, `plot`, `audit`, `report`, in that order as
   modules under `baseline.stpq.p0_execution_aware_validation`. `audit` needs
   NVML visibility to confirm our processes have released GPU memory.

Never point these scripts at a historical result directory. To conduct a new
run, select new code/output/cache roots first; the present paths preserve this
completed experiment. The allocator must not import quality-result readers.
Production kernel support is statically audited; generic compatible layouts
are not new production measurements. PCA and STPQ diagnostics are distinct.
