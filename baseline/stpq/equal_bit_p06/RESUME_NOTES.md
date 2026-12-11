# Resource interruption and automatic continuation

The original GPU6 queue completed LAION, then detected an external user's GPU6
PID during the first Cohere configuration. The guard terminated only our own
Cohere worker. Its incomplete artifacts and original audit/logs are archived
under `attempts/01_gpu6_contention/`; they are not formal completed results.
All eight GPUs were occupied at the subsequent check.

`resume.py` preserves and hashes the completed LAION directory, verifies every
original measurement source and protected-file hash, then waits detached for an
idle V100. It never terminates foreign jobs. It runs GPU tests and remaining
datasets serially. If a foreign PID appears during a worker, only our worker is
stopped, the entire partial dataset attempt is archived, and it waits for another
idle card before restarting that dataset. Thus partial contaminated attempts do
not enter the delivered grid. Dataset/GPU assignments and waiting snapshots are
recorded in AUDIT.json and RESOURCE_WAIT.jsonl. No algorithm, parameter, metric,
or completed LAION result is changed by this continuation.

The task remains incomplete until all datasets, aggregation and final audit pass.
Queue timestamps and per-dataset completion metadata are authoritative; an active
waiting process is not reported as a completed experiment.
