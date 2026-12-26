# P7 joint split and search selection

Run from /home/lwx, main, in TCR. Set P7_RUN to a fresh ID and use the environment in run.sh. Keep device assignments exclusive for the lifetime of each dataset. Only use the two P7 directories and the private cache. The P6 native isolation library and the P5 base-only manifest are prerequisites. No production defaults change.

- freeze.py seals the source records and reference pool. history.py reads only archival metadata and runs independently.
- micro.py measures V100 synthetic costs and actual per-width distortion. compile.py changes dispatch instantiation only.
- probe.py, model.py, joint.py and diagnostics.py run before seal.py. Group comparisons and production-prefix checks are independent. A first failed import of SciPy was resolved by using coordinate descent for NNLS. Reserve the microbenchmark GPU until the process exits, including JIT time.
- formal.py loads held-out data only after the all-selection lock. pair.py repeats the query grid only for failed indexes, then locks and independently times the comparison set. Native repeated calls can differ, so the retry retains three ID hashes and hit counts and uses the first call. Storage and latency thresholds remain fixed.
- build.py does fresh window-C builds. Its child validates the already built automatic index after the timer, without returning quality to the selector. verify.py, bias.py and calpair.py are independent post-lock checks.
- collect.py and diagnose_results.py aggregate original measurements. plot.py and report.py render the deliverable. Run audit.py last. Existing locks must match. Never merge data from different run IDs.

No automatic writes to the project memory or other historical directories. Large transient files and per-query hit matrices live under .cache/stpq/p7_auto_split/$P7_RUN. All persistent raw timing, quality aggregates, source digests and small audit files are under V100/stpq/p7_auto_split/$P7_RUN.
