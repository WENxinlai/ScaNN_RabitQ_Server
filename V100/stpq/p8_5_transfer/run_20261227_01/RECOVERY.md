# Run 20261227_01 · recovery record

The first build launcher started seven workers on the assigned cards at approximately 19:24:40 UTC+8. They stopped progressing during host-side memory pressure before warmup. Only these seven workers were stopped at about 19:27:48. No pre-existing GPU work was stopped. Their start files and matching log hashes are in UPLOAD_ATTEMPTS.csv. Local stdout is under logs/. The terminal time for these attempts is an estimate and is used only for total card-hours.

IO_LOCK fixes the change to process-local transparent huge page handling and 4096-row uploads. The normalized input hash is verified byte-for-byte. Workers reused the existing development checkpoints and version decision. No failed scored measurement was discarded. Worker exit and start records identify the completed sessions. All timed builds begin after upload and verification.

The original workspace has unrelated tracked edits, including a queue log with trailing whitespace. Their tracked diff SHA256 before the run was 1415e3ba5d70aa119cce7da1916f169c78f9ea630e3fb65fdf3678e9cbe3793a. No unrelated edits are staged for this experiment.
