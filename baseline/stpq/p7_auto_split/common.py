from baseline.stpq.p5_lite.common import *
import subprocess,sys,itertools
P5=OUT
P6=ROOT/'V100/stpq/p6_3bc_fused/run_20261223_01'
RUN=os.getenv('P7_RUN','run_20261223_01')
OUT=ROOT/'V100/stpq/p7_auto_split'/RUN
CACHE=ROOT/'.cache/stpq/p7_auto_split'/RUN
CODE=Path(__file__).parent
def seal(name,obj):
    f=OUT/(name+'.json')
    assert not f.exists(),f
    dump(f,obj)
    f.with_suffix('.sha256').write_text(sha(f)+'\n')
def locked(name='EXPERIMENT_LOCK'):
    f=OUT/(name+'.json')
    assert sha(f)==f.with_suffix('.sha256').read_text().strip()
    return read(f)
def table(f):
    with open(f) as h:return list(csv.DictReader(h))
def shapes(d):
    return [(h,m,d-h-m) for h in range(32,min(d-64,256)+1,32) for m in range(32,d-h,32)]
def check():
    import torch
    configure()
    assert torch.cuda.device_count()==1 and 'V100-SXM2-32GB' in torch.cuda.get_device_name()
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    assert uuid.startswith('GPU-')
    ps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    assert all(int(x.split(',')[1])==os.getpid() for x in ps.splitlines() if uuid in x),ps
    return uuid
def stats(v):
    return dict(zip(['q25','median','q75'],np.quantile(v,[.25,.5,.75])))
