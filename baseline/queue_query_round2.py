"""Wait for an idle V100; correctness, memcheck, LAION, then SIFT in separate processes."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
ENV=Path('/home/lwx/.conda/envs/TCR')


def idle_cards():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=10)
    occupied={line.split(',')[0].strip() for line in procs.splitlines()}
    return [x[0] for line in text.splitlines() if (x:=[v.strip() for v in line.split(',')]) and x[1] not in occupied and int(x[2])<256 and int(x[3])<5]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    status=a.output_dir/'QUEUE.json'
    if status.exists():
        if not a.resume:raise FileExistsError('Existing queue: inspect status then use --resume only after its process exits')
        r=json.loads(status.read_text())
        try:os.kill(r['pid'],0)
        except ProcessLookupError:pass
        else:raise RuntimeError('Previous queue still exists; refusing duplicate execution')
        if r['steps']:raise RuntimeError('Started steps require manual review before resume; no automatic result overwrites')
        r.setdefault('resumed_from',[]).append({'pid':r['pid'],'status':r['status'],'updated':r['updated']})
        r.update(status='waiting_for_idle_gpu',pid=os.getpid())
    else:r={'status':'waiting_for_idle_gpu','pid':os.getpid(),'started':datetime.now(timezone.utc).isoformat(),'sequential_datasets':['LAION','SIFT'],'steps':[]}
    def save():
        r['updated']=datetime.now(timezone.utc).isoformat();tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(status)
    save();lock=None
    try:
        candidate=None;streak=0
        while lock is None:
            ids=idle_cards()
            pick=candidate if candidate in ids else (ids[0] if ids else None)
            streak=streak+1 if pick is not None and pick==candidate else (1 if pick is not None else 0);candidate=pick
            if streak>=3:
                handle=open(f'/tmp/lwx-query-round2-gpu{pick}.lock','w')
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);lock=handle
                except BlockingIOError:handle.close();candidate=None;streak=0
            if lock is None:
                r['idle_candidates']=ids;save();print('Waiting for idle GPU',ids,flush=True);time.sleep(10)
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=candidate;env.pop('RABITQ_QUERY_BACKEND',None)
        r.update(status='running',gpu=candidate);save()
        steps=[('correctness',[str(ENV/'bin/python'),'-u','baseline/test_query_tiles_v2.py','--output',str(a.output_dir/'CORRECTNESS.json')]),
               ('memcheck',[str(ENV/'bin/compute-sanitizer'),'--tool','memcheck','--error-exitcode','1',str(ENV/'bin/python'),'-u','baseline/test_query_tiles_v2.py','--output',str(a.output_dir/'MEMCHECK_CORRECTNESS.json')])]
        proof=a.output_dir/'shared_gpu_validation'/'VALIDATION.json'
        if proof.exists():
            v=json.loads(proof.read_text())
            assert v['status']=='passed' and v['memcheck_errors']==0
            for name,digest in v['source_sha256'].items():
                assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, 'Validation source changed: '+name
            for name,digest in v['artifact_sha256'].items():
                assert hashlib.sha256((proof.parent/name).read_bytes()).hexdigest()==digest
            r['correctness_reused']=str(proof);steps=[];save()
        steps += [(ds,[str(ENV/'bin/python'),'-u','baseline/benchmark_query_round2.py','--dataset',ds,'--output',str(a.output_dir/f'{ds}.json')]) for ds in ['LAION','SIFT']]
        for name,cmd in steps:
            # A previous process must exit completely before the next dataset starts.
            for _ in range(12):
                if candidate in idle_cards():break
                time.sleep(5)
            else:raise RuntimeError('Selected GPU occupied before '+name+'; no concurrent test launched')
            row={'name':name,'started':datetime.now(timezone.utc).isoformat(),'command':cmd};r['steps'].append(row);save()
            with (a.output_dir/f'{name}.log').open('x') as log:
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);row['pid']=child.pid;save();code=child.wait()
            row.update(exit_code=code,finished=datetime.now(timezone.utc).isoformat());save()
            if code:raise RuntimeError(f'{name} failed, exit {code}; inspect its log')
        r['status']='complete'
    except Exception as exc:r.update(status='failed',error=repr(exc));raise
    finally:
        save()
        if lock is not None:lock.close()


if __name__=='__main__':main()
