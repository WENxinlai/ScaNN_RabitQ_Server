from baseline.stpq.p6_3a_precision.common import *
from baseline.stpq.p6_3a_precision.common import OUT as PREV
from baseline.stpq.p6_build_profile.common import sync,CACHE as OLD_CACHE
from baseline.stpq.p6_build_profile.launch import idle
import shutil,gc,traceback,hashlib
CODE=Path(__file__).resolve().parent
RUN=os.getenv('P63BC','run_20261223_01')
OUT=ROOT/'V100/stpq/p6_3bc_fused'/RUN
CACHE=ROOT/'.cache/stpq/p6_3bc_fused'/RUN
VERS=['V0','V1','V2','V3','V4','V5S','V5G','V41']
POOL=VERS[2:7]
EXTRA=['R3set','R2.6']
MOD='baseline.stpq.p6_3bc_fused.'
def seal(name,obj):
    f=OUT/(name+'.json')
    assert not f.exists(),f
    dump(f,obj)
    f.with_suffix('.sha256').write_text(sha(f)+'\n')
def locked(name='EXPERIMENT_LOCK'):
    f=OUT/(name+'.json')
    assert f.with_suffix('.sha256').read_text().strip()==sha(f)
    return read(f)
def env(u):
    return dict(os.environ,CUDA_VISIBLE_DEVICES=u,CUDA_HOME=str(PY.parent.parent),PATH=str(PY.parent)+':'+os.environ['PATH'],MAX_JOBS='2',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TORCH_EXTENSIONS_DIR=str(CACHE/'extensions'),PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(CACHE))
def preflight():
    import torch
    configure()
    assert torch.cuda.device_count()==1 and 'V100-SXM2-32GB' in torch.cuda.get_device_name()
    assert shutil.disk_usage(ROOT).free>5*2**30
    return exclusive()
def launch(kind,dslist):
    free=idle()
    jobs=[]
    for d in dslist:
        dest=OUT/d
        dest.mkdir(exist_ok=True)
        if (dest/(kind+'.done')).exists():continue
        while True:
            reserved=[read(p)['uuid'] for p in OUT.glob('*/DEVICE.json') if p.parent!=dest]
            f=dest/'DEVICE.json'
            u=read(f)['uuid'] if f.exists() else next((v for v in free if v not in reserved),None)
            if u and u in free:break
            time.sleep(15);free=idle()
        free.remove(u)
        if not f.exists():dump(f,dict(uuid=u))
        cmd=[str(PY),'-B','-u','-m',MOD+kind,d]
        path=OUT/'logs'/f'{kind}_{d}_{time.time_ns()}.log'
        with path.open('x') as log:
            p=subprocess.Popen(cmd,cwd=ROOT,env=env(u),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append((d,p))
        dump(path.with_suffix('.json'),dict(pid=p.pid,uuid=u,start=time.time(),cmd=cmd))
        print(d,p.pid,u,flush=True)
    rc={d:p.wait() for d,p in jobs}
    print(rc)
    if any(rc.values()):sys.exit(1)
def execute(kind,fn):
    d=sys.argv[1]
    root=OUT/d
    assert not (root/(kind+'.done')).exists()
    u=preflight()
    assert read(root/'DEVICE.json')['uuid']==u
    try:
        fn(d)
        exclusive()
        dump(root/(kind+'.done'),dict(time=time.time(),uuid=u,pid=os.getpid()))
    except Exception:
        dump(root/(kind+str(time.time_ns())+'.failure.json'),dict(error=traceback.format_exc()))
        raise
if __name__=='__main__':launch(sys.argv[1],sys.argv[2:] or DATASETS)
