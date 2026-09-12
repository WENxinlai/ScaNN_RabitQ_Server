# Interrupted first T2I Ours process

The process exited with no completed build or query measurements. Its initial metadata is preserved in `T2I/ours_interrupted.json`. The original tool session was unavailable, so no exit code or stderr could be recovered; the cause is unknown. A fresh run uses `T2I/ours.json`, with full stdout/stderr redirected to `suite_resume.log`. No completed run is overwritten.
