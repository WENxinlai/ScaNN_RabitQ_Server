"""Detached continuation after the active offline queue, without new timings."""
import subprocess
import time
from .common import *

def main():
    while not (OUT/'QUEUE_offline_COMPLETE.json').exists():
        state=json.loads((OUT/'QUEUE_STATUS.json').read_text())
        if state.get('kind')=='offline' and state.get('status')=='failed':
            dump(OUT/'FINISH_STATUS.json',dict(status='blocked',reason=state));return
        time.sleep(5)
    for module,args in [('queue',['observations']),('report',[]),('audit',[])]:
        p=subprocess.run([str(PYTHON),'-B','-u','-m','V100.stpq.sec3_and_modeb_study.'+module,*args],cwd=ROOT)
        if p.returncode or (module=='queue' and not (OUT/'QUEUE_observations_COMPLETE.json').exists()):
            dump(OUT/'FINISH_STATUS.json',dict(status='failed',module=module,returncode=p.returncode));return
    dump(OUT/'FINISH_STATUS.json',dict(status='complete'))

if __name__=='__main__':main()
