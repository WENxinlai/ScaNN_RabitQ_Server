"""Start an auditable detached queue, surviving client disconnects."""
import os
import subprocess
import time
from .common import ROOT, RUN, dump


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    log=RUN/'QUEUE.log'
    with log.open('a') as stream:
        proc=subprocess.Popen([str(ROOT/'.conda/envs/TCR/bin/python'),'-u','-m',
                               'baseline.rabitq_comparison.suite'],cwd=ROOT,
                              stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                              start_new_session=True)
    dump(RUN/'LAUNCH.json',dict(pid=proc.pid,epoch=time.time(),log=str(log),detached=True))
    print(f'Queue PID {proc.pid}; log: {log}',flush=True)


if __name__=='__main__': main()
