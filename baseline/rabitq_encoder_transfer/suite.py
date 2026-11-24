"""Detached serial queue. Abort own worker on GPU interference; preserve partial runs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from baseline.rabitq_comparison.common import ROOT,dump,digest
from baseline.rabitq_comparison.gpu import NVML

RUN=ROOT/'V100/rabitq_comparison/20261124_encoder_transfer_v1'


def sources():
    result=[]
    for folder in ('baseline/rabitq_encoder_transfer','baseline/query_quantization_ablation','baseline/query_kernels','baseline/index_build_kernels'):
        result.extend(p for p in (ROOT/folder).iterdir() if p.suffix in ('.py','.cu','.cpp'))
    result.extend(ROOT/p for p in ('integration_copy.py','gemini_quantize.py'))
    result.append(ROOT/'.cache/rabitq_comparison/encoder_transfer/bridge.so')
    return {str(p):digest(p) for p in sorted(result)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=1);a=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    lock=open(RUN/'queue.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((RUN/'CORRECTNESS.json').read_text())['status']=='passed'
    frozen=sources();path=RUN/'LOCK.json'
    if path.exists(): assert json.loads(path.read_text())['sources']==frozen
    else:dump(path,dict(sources=frozen,protocol_sha256=digest(ROOT/'baseline/rabitq_encoder_transfer/PROTOCOL.md'),gpu=a.gpu))
    nv=NVML();selected=nv.state(a.gpu)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=selected['uuid'],TORCH_CUDA_ARCH_LIST='7.0',
        OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MAX_JOBS='2',CUDA_MODULE_LOADING='EAGER')
    env['PATH']=str(ROOT/'.conda/envs/TCR/bin')+':'+env.get('PATH','')
    affinity=sorted(os.sched_getaffinity(0))[:8];os.sched_setaffinity(0,affinity)
    dump(RUN/'ENVIRONMENT.json',dict(gpu=selected,cpu_affinity=affinity,python=str(ROOT/'.conda/envs/TCR/bin/python')))
    try:
        for ds in ('SIFT','T2I'):
            output=RUN/(ds+'.json')
            if output.exists():
                assert json.loads(output.read_text())['status']=='complete','Preserve and archive failed job before restart'
                continue
            while not nv.idle(a.gpu):
                dump(RUN/'PROGRESS.json',dict(status='waiting_for_gpu',dataset=ds,gpu=a.gpu,epoch=time.time()))
                time.sleep(30)
            assert sources()==frozen
            cmd=[str(ROOT/'.conda/envs/TCR/bin/python'),'-u','-m','baseline.rabitq_encoder_transfer.worker',
                 '--dataset',ds,'--output',str(output)]
            with (RUN/(ds+'.log')).open('x') as log,(RUN/(ds+'.gpu.jsonl')).open('x') as trace:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                dump(RUN/'PROGRESS.json',dict(status='running',dataset=ds,gpu=a.gpu,pid=proc.pid,epoch=time.time()))
                contamination=[]
                try:
                    while proc.poll() is None:
                        state=nv.state(a.gpu);state['epoch']=time.time()
                        trace.write(json.dumps(state)+'\n');trace.flush()
                        other=[x for x in state['processes'] if x['pid']!=proc.pid]
                        if other:
                            contamination.append(state);proc.terminate();break
                        time.sleep(.2)
                    rc=proc.wait()
                except BaseException:
                    proc.terminate();proc.wait();raise
            dump(RUN/(ds+'_EXECUTION.json'),dict(exit_code=rc,contamination=contamination,command=cmd,gpu_uuid=selected['uuid']))
            assert rc==0 and not contamination
            assert json.loads(output.read_text())['status']=='complete'
        assert sources()==frozen
        subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-m','baseline.rabitq_encoder_transfer.summarize'],cwd=ROOT,check=True)
        dump(RUN/'PROGRESS.json',dict(status='complete',datasets=['SIFT','T2I'],epoch=time.time()))
    except BaseException as exc:
        dump(RUN/'PROGRESS.json',dict(status='failed',error=repr(exc),epoch=time.time()));raise


if __name__=='__main__':main()
