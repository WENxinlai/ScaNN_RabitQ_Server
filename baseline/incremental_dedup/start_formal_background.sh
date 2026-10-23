#!/usr/bin/env bash
# Launch recovery of the approved formal grid independently of the login terminal.
set -euo pipefail
cd /home/lwx
run_dir="$(realpath -e "${1:-V100/semantic_dedup_incremental/20261022_formal_v1}")"
if [[ "$(dirname "$run_dir")" != /home/lwx/V100/semantic_dedup_incremental ]]; then
  echo 'Expected an existing incremental-dedup run directory.' >&2
  exit 1
fi
run_name="$(basename "$run_dir")"
cache_dir="/home/lwx/.cache/semantic_dedup_incremental/$run_name"
mkdir -p "$cache_dir"
if ! flock -n "$cache_dir/recovery.lock" true; then
  echo 'A recovery supervisor is already running; no duplicate job launched.'
  echo "Progress: $run_dir/PROGRESS.md"
  exit 0
fi
/home/lwx/.conda/envs/TCR/bin/python -B - "$run_dir" <<'PY'
import json, subprocess, sys
from pathlib import Path
run = Path(sys.argv[1])
lock = json.loads((run/'LOCK.json').read_text())
assert lock['user_confirmed'] and int(lock['gpu']) == 0
final = json.loads((run/'FINALIZATION.json').read_text())
assert final['status'] != 'complete', 'This run is already complete'
gpu = subprocess.check_output(['nvidia-smi', '--id=0',
    '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader'], text=True).strip()
assert gpu == 'GPU-b784bec4-8a6c-c644-f478-271d959a084f, 0 MiB, 0 %', f'Required GPU0 is not idle: {gpu}'
PY
attempt_id="$(date -u +%Y%m%dT%H%M%S_%N)"
archive_dir="/home/lwx/V100/semantic_dedup_incremental/${attempt_id}_recovery"
log_path="$cache_dir/background_${attempt_id}.log"
# Ignore terminal hangups, create a new session, and detach all three streams.
nohup setsid bash baseline/incremental_dedup/run.sh 0 prepare -B -m \
  baseline.incremental_dedup.recover_formal --run "$run_dir" --archive "$archive_dir" \
  </dev/null >"$log_path" 2>&1 &
job_pid=$!
printf '%s\n' "$job_pid" >"$cache_dir/background_${attempt_id}.pid"
sleep 2
if ! kill -0 "$job_pid" 2>/dev/null; then
  echo "Supervisor exited during startup. Inspect: $log_path" >&2
  tail -n 20 "$log_path" >&2
  exit 1
fi
printf 'Background PID: %s\nLog: %s\nProgress: %s/PROGRESS.md\n' "$job_pid" "$log_path" "$run_dir"
