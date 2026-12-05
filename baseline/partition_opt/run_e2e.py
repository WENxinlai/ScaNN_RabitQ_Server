"""Resumable detached serial queue; explicit job manifest, no hidden tuning."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from .bench_solvers import ROOT,OUT,CACHE,dump
OUT=OUT/'e2e';CACHE=CACHE/'e2e'

def mean_time(z):return sum(r['times']['total_partition_time'] for r in z['builds'])/3

def choose(ds):
    ref=json.loads((OUT/ds/'full_scann/RESULT.json').read_text())
    truth={(p['batch'],p['top_c']):p['recall_at10'] for p in ref['points']}
    candidates=[]
    for p in (OUT/ds).glob('w*_cg3/RESULT.json'):
        z=json.loads(p.read_text());loss=max(truth[r['batch'],r['top_c']]-r['recall_at10'] for r in z['points'])
        candidates.append(dict(name=p.parent.name,config=z['builds'][0]['config'],max_recall_drop=loss,time_s=mean_time(z),quality_pass=loss<=.0015))
    assert len(candidates)==12
    good=[r for r in candidates if r['quality_pass']]
    best=min(good,key=lambda r:r['time_s']) if good else min(candidates,key=lambda r:(r['max_recall_drop'],r['time_s']))
    dump(OUT/ds/'SELECTION.json',dict(selected=best,candidates=candidates,any_quality_pass=bool(good),rule='all measured batch/top_c drops <= .0015; fastest passing; otherwise minimum worst drop diagnostic'))
    return best


def main(a):
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    lock=open(OUT/'queue.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1',TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2')
    env['PATH']=str(Path(sys.executable).parent)+':'+env['PATH']
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'baseline/partition_opt').glob('*.py')}
    for n in ('scann_indexing.py','gemini_quantize.py','integration_copy.py','baseline/index_build_kernels/optimized.py','baseline/index_build_kernels/cached.py','baseline/index_build_kernels/incremental.py','baseline/index_build_kernels/ops.cu'):
        sources[n]=hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
    if not (OUT/'SOURCE_LOCK.json').exists():dump(OUT/'SOURCE_LOCK.json',sources)
    done=[];start=time.time()
    def call(ds,name,method,extra=()):
        dest=OUT/ds/name;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'RESULT.json').exists():
            assert json.loads((dest/'RESULT.json').read_text())['status']=='complete'
            done.append([ds,name,'reused']);return
        dump(OUT/'PROGRESS.json',dict(status='running',active=[ds,name],completed=done,total=54,gpu=a.gpu,pid=os.getpid(),started=start))
        if method=='balanced' and not (dest/'NATIVE.json').exists():
            # Serialize only one normalized base at a time to bridge environments.
            tmp=CACHE/'native_input.npy';cp=CACHE/ds/name;cp.mkdir(parents=True,exist_ok=True)
            export=f"from baseline.stpq.bench_cuda_v2 import load_data; import numpy as np; np.save({str(tmp)!r},load_data({ds!r})[0])"
            subprocess.run([sys.executable,'-c',export],cwd=ROOT,env=env,check=True)
            ce=dict(env,LD_LIBRARY_PATH='/home/lwx/.conda/envs/cuvs_env/lib:'+env.get('LD_LIBRARY_PATH',''))
            with open(dest/'NATIVE.log','w') as f:
                rc=subprocess.call(['/home/lwx/.conda/envs/cuvs_env/bin/python','-m','baseline.partition_opt.cuvs_worker','--input',str(tmp),'--out',str(dest),'--cache',str(cp/'partition.npz')],cwd=ROOT,env=ce,stdout=f,stderr=subprocess.STDOUT)
            tmp.unlink(missing_ok=True)
            if rc:raise RuntimeError(f'{ds} native cuVS failed {rc}')
        with open(dest/'RUN.log','w') as f:
            rc=subprocess.call([sys.executable,'-m','baseline.partition_opt.bench_partition','--dataset',ds,'--name',name,'--method',method,*extra],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if rc:raise RuntimeError(f'{ds}/{name} exit {rc}')
        done.append([ds,name,'complete']);print(done[-1],flush=True)
    try:
        for ds in ('SIFT','LAION','GIST'):
            for method in ('full_scann','ordinary','spherical','emeans','balanced'):call(ds,method,method)
            for frac in (.25,.5,1.):
                for warm,refine in ((20,0),(15,3),(15,5),(20,5)):
                    name=f'w{warm}_r{refine}_f{frac:g}_cg3'
                    call(ds,name,'two_stage',('--frac',str(frac),'--warm',str(warm),'--refine',str(refine),'--solver','cg3'))
            best=choose(ds);c=best['config'];name=best['name'].replace('_cg3','_cg5')
            call(ds,name,'two_stage',('--frac',str(c['frac']),'--warm',str(c['warm']),'--refine',str(c['refine']),'--solver','cg5'))
        after={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
        dump(OUT/'PROGRESS.json',dict(status='complete',completed=done,total=54,source_unchanged=after==sources,elapsed_s=time.time()-start))
    except Exception as exc:
        dump(OUT/'PROGRESS.json',dict(status='failed',completed=done,error=repr(exc),pid=os.getpid()));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',default='6');main(p.parse_args())
