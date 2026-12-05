"""Read-only GPU process sampling during the detached queue."""
import json
import subprocess
import time
from .bench_solvers import OUT

OUT=OUT/'e2e'
with open(OUT/'GPU_MONITOR.jsonl','a',buffering=1) as stream:
    while True:
        state=json.loads((OUT/'PROGRESS.json').read_text())
        devices=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu',
                                '--format=csv,noheader'],capture_output=True,text=True)
        processes=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory',
                                  '--format=csv,noheader'],capture_output=True,text=True)
        stream.write(json.dumps(dict(timestamp=time.time(),queue_status=state['status'],
             active=state.get('active'),devices=devices.stdout,processes=processes.stdout))+'\n')
        if state['status']!='running':break
        time.sleep(20)
