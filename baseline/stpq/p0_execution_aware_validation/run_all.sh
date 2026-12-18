#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
/home/lwx/.conda/envs/TCR/bin/python -B - <<'PY'
import subprocess
from pathlib import Path
log=Path('V100/stpq/p0_execution_aware_validation/logs/scheduler.log').open('ab',buffering=0)
p=subprocess.Popen(['/home/lwx/.conda/envs/TCR/bin/python','-B','-u','-m','baseline.stpq.p0_execution_aware_validation.scheduler'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('Detached GPU scheduler PID:',p.pid)
PY
