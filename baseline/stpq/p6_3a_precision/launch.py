from .common import *
def smi(args):
    return subprocess.check_output(['nvidia-smi',args,'--format=csv,noheader,nounits'],text=True)
def main():
    lock()
    jobs=[]
    busy=smi('--query-compute-apps=gpu_uuid')
    free=[]
    for ln in smi('--query-gpu=uuid,name,memory.used,utilization.gpu').splitlines():
        u,name,mem,util=ln.split(', ')
        if u not in busy and 'V100-SXM2-32GB' in name and int(mem)<100 and int(util)==0:free.append(u)
    dslist=[ds for ds in (sys.argv[1:] or DATASETS) if not (OUT/ds/'AUDIT.json').exists()]
    assert len(free)>=len(dslist),(dslist,free)
    (OUT/'logs').mkdir(parents=True,exist_ok=True)
    for d,u in zip(dslist,free):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,CUDA_HOME=str(PY.parent.parent),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MAX_JOBS='2',PYTHONDONTWRITEBYTECODE='1',TORCH_EXTENSIONS_DIR=str(CACHE/'extensions'))
        log=OUT/'logs'/f'{d}_{time.time_ns()}.log'
        with log.open('x') as f:
            p=subprocess.Popen([str(PY),'-B','-u','-m','baseline.stpq.p6_3a_precision.worker',d],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append((d,p))
        print(d,u,p.pid,log,flush=True)
    rc={d:p.wait() for d,p in jobs}
    print(rc)
    if any(rc.values()):sys.exit(1)
if __name__=='__main__':main()
