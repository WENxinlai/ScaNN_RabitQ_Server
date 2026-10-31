"""Resumable serial queue. Default prints plan; --execute starts GPU workers.

Launch --execute only after explicit confirmation of L2_COMPARISON_PROTOCOL.md.
Use nohup setsid so the queue survives SSH disconnects.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from .runner import ROOT,write


def jobs(methods=('ours',)):
    # Separate 100K gate before any million-scale configuration.
    if 'ours' in methods:
        for batch in (1000,10000):
            yield dict(method='ours',n=100000,batch=batch,top_c=512,repeat=0)
    for repeat in range(3):
        for method in methods:
            if method=='ours':
                for batch in (1000,10000):
                    for top_c in (1,2,4,8,16,32,64,128,256,512):
                        yield dict(method=method,n=1000000,batch=batch,top_c=top_c,repeat=repeat)
            else:
                for iterations in (2,4,8,12,20):
                    yield dict(method=method,n=1000000,iterations=iterations,repeat=repeat)


def name(job):
    knob=f"b{job['batch']}_c{job['top_c']}" if job['method']=='ours' else f"iter{job['iterations']}"
    return f"{job['n']}/{job['method']}/{knob}/rep{job['repeat']}"


def sources():
    paths=list((ROOT/'baseline/self_join_adapter').glob('*.py'))
    paths += [ROOT/'scann_indexing.py',ROOT/'gemini_quantize.py']
    for directory in ('index_build_kernels','query_kernels'):
        for suffix in ('*.py','*.cu','*.cpp'):
            paths+=list((ROOT/'baseline'/directory).glob(suffix))
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'V100/similarity_join_analysis/20261031_self_join_l2_formal')
    p.add_argument('--arrays',type=Path,default=Path('/tmp/lwx_self_join_l2/formal_arrays'))
    p.add_argument('--gpu',default='0')
    p.add_argument('--methods',nargs='+',choices=['ours','cuvs','tagore'],default=['ours'])
    p.add_argument('--execute',action='store_true')
    a=p.parse_args(); grid=list(jobs(a.methods))
    if not a.execute:
        print(json.dumps(dict(status='plan_only',jobs=len(grid),grid=grid),indent=2)); return
    a.out.mkdir(parents=True,exist_ok=True)
    a.arrays.mkdir(parents=True,exist_ok=True)
    config=dict(gpu=a.gpu,methods=a.methods,grid=grid,arrays=str(a.arrays))
    configfile=a.out/'QUEUE_CONFIG.json'
    if configfile.exists():
        assert json.loads(configfile.read_text())==config,'Queue configuration changed: use a new output directory'
    else:
        write(configfile,config)
    manifest=sources()
    sourcefile=a.out/'SOURCE.json'
    if sourcefile.exists():
        assert json.loads(sourcefile.read_text())==manifest,'Source changed: use a new result directory'
    else:
        write(sourcefile,manifest)
    # Preserve the exact dependency sources outside Git, including currently
    # uncommitted build optimizations. Do not stage unrelated working files.
    for source,digest in manifest.items():
        dest=a.arrays/'sources'/digest/Path(source).name
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists(): shutil.copyfile(source,dest)
    started=time.time(); done=0
    try:
        for job in grid:
            assert sources()==manifest,'Source changed during queue'
            relative=name(job); target=a.out/relative; arrays=a.arrays/relative
            old=target/'RESULT.json'
            if old.exists():
                r=json.loads(old.read_text()); file=Path(r['neighbors_file'])
                assert file.exists() and hashlib.sha256(file.read_bytes()).hexdigest()==r['neighbors_file_sha256']
            else:
                assert shutil.disk_usage(a.arrays).free>512*1024**2,'Insufficient array disk space'
                assert shutil.disk_usage(a.out).free>32*1024**2,'Insufficient metadata disk space'
                target.mkdir(parents=True,exist_ok=True)
                env=os.environ.copy(); env.update(SELF_JOIN_GPU=a.gpu,CUDA_VISIBLE_DEVICES=a.gpu,
                    OMP_NUM_THREADS='24',OPENBLAS_NUM_THREADS='24',MKL_NUM_THREADS='24',
                    NVIDIA_TF32_OVERRIDE='0',CUPY_TF32='0',CUPY_CACHE_DIR='/tmp/lwx_self_join_20261031/cupy_cache')
                if job['method']=='ours':
                    cmd=['bash',str(ROOT/'baseline/self_join_adapter/run_ours.sh'),'baseline.self_join_adapter.l2_worker']
                else:
                    conda=ROOT/'.conda/envs/cuvs_env'
                    env.update(PATH=str(conda/'bin')+':'+env['PATH'],LD_LIBRARY_PATH=str(conda/'lib'))
                    cmd=[str(conda/'bin/python'),'-u','-m','baseline.self_join_adapter.l2_worker']
                for key,value in job.items(): cmd += ['--'+key.replace('_','-'),str(value)]
                cmd += ['--out',str(target),'--arrays',str(arrays)]
                write(a.out/'STATUS.json',dict(state='running',current=relative,done=done,total=len(grid),queue_pid=os.getpid(),started=started))
                with (target/'RUN.log').open('a') as log:
                    subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                r=json.loads(old.read_text())
            assert sources()==manifest,'Source changed during worker'
            if job['n']==100000:
                assert r['quality']['valid'] and r['recall_at10']>.8,'100K correctness/quality gate failed'
            done+=1
            print(json.dumps(dict(done=done,total=len(grid),point=relative,time_s=r['total_s'],recall=r['recall_at10'])),flush=True)
        write(a.out/'STATUS.json',dict(state='measurements_complete',done=done,total=len(grid),started=started,ended=time.time(),report_pending=True))
        if a.methods==['ours']:
            subprocess.run([sys.executable,str(ROOT/'draw/draw_self_join_l2.py'),'--root',str(a.out)],check=True,cwd=ROOT)
            write(a.out/'STATUS.json',dict(state='complete',done=done,total=len(grid),started=started,ended=time.time(),report_pending=False))
    except Exception as error:
        write(a.out/'STATUS.json',dict(state='stopped',done=done,total=len(grid),error=repr(error),started=started,ended=time.time()))
        raise


if __name__=='__main__':
    main()
