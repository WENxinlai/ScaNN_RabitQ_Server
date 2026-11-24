"""Launch after correctness passes; session survives disconnection."""
import subprocess
import time
from baseline.rabitq_comparison.common import ROOT,dump
from .suite import RUN


def main():
    with (RUN/'QUEUE.log').open('a') as log:
        proc=subprocess.Popen([str(ROOT/'.conda/envs/TCR/bin/python'),'-u','-m',
            'baseline.query_quantization_ablation.suite','--gpu','1'],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    dump(RUN/'LAUNCH.json',dict(pid=proc.pid,epoch=time.time(),detached=True))
    print('Detached queue PID',proc.pid,flush=True)


if __name__=='__main__':main()
