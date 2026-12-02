"""Approved cache-update/argmin ablation; formal timing excludes all audits."""
import argparse,gc,hashlib,json,os,subprocess,time
from pathlib import Path
from unittest.mock import patch
from baseline.partition_profile.run import dump,hashes,attribute
ROOT=Path('/home/lwx');RUN=ROOT/'V100/index_build_optimization/20261202_assignment_layout_v2'
CACHE=ROOT/'.cache/center_update_profile/20261202_assignment_layout_v2'

def factory(x,method,k,threshold=.1,variant='warp'):
    from baseline.center_update_profile.run import new_builder
    from baseline.center_update_profile.solve_workspace import SolveWorkspaceBuilder
    from .fused import LayoutBuilder
    b=new_builder(x,SolveWorkspaceBuilder if variant=='current' else LayoutBuilder)
    b.linear_batch=256;b.reuse_workspace=False;b.assignment_variant=variant
    return b

def setup():
    from baseline.partition_profile.run import setup as init
    from .fused import load_ops
    init();load_ops()

def fit(x,c,variant,max_iters=100):
    from baseline.partition_ablation import controlled
    if variant=='ordinary':return controlled.fit(x,c,'ordinary',max_iters=max_iters)
    with patch.object(controlled,'make_builder',lambda *a,**kw:factory(*a,**kw,variant=variant)):
        return controlled.fit(x,c,'anisotropic',max_iters=max_iters)

def smoke():
    import torch
    setup();torch.manual_seed(100);checks=[]
    for variant in ('store2d','warp','hybrid'):
        for d in (128,200,512):
            x=torch.nn.functional.normalize(torch.randn(521,d,device='cuda'),dim=1)
            a=factory(x,'anisotropic',73,variant='current');b=factory(x,'anisotropic',73,variant=variant)
            ca=x[:73].clone();cb=ca.clone()
            for it in range(4):
                la,va=a.assign(ca);lb,vb=b.assign(cb)
                assert torch.equal(la,lb) and torch.equal(va,vb) and torch.equal(a.loss_cache,b.loss_cache)
                a.update(la,ca);b.update(lb,cb);assert torch.equal(ca,cb)
            # Completely unchanged and sparse changed columns; partial sample tile.
            for changed in ([],[0,17,72],[]):
                ca[changed]+=.001;cb[changed]+=.001
                la,va=a.assign(ca);lb,vb=b.assign(cb)
                assert torch.equal(la,lb) and torch.equal(va,vb) and torch.equal(a.loss_cache,b.loss_cache)
            checks.append(dict(variant=variant,d=d,trajectory=4,unchanged_and_sparse=True,exact=True))
    from .fused import load_ops
    # Reduction edge cases are checked against the existing torch.min contract.
    for k in (1,17,257,2000):
        cache=torch.randn(7,k,device='cuda');cache[0]=1;cache[1]=float('inf');cache[2,0]=float('nan');cache[3,0]=-float('inf')
        cache[4]=0;cache[4,0]=-0.
        v,l=cache.min(1);bad=torch.isnan(v)|(v==float('inf'));v[bad]=float('inf');l[bad]=-1
        outv=torch.empty_like(v);outl=torch.empty_like(l)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            load_ops().run(torch.empty((7,0),device='cuda'),torch.ones(7,device='cuda'),torch.empty(0,device='cuda'),
                torch.ones(7,device='cuda'),torch.full((k,),-1,device='cuda',dtype=torch.int64),cache,outl,outv)
        torch.cuda.current_stream().wait_stream(stream)
        assert torch.equal(l,outl) and torch.equal(v.view(torch.int32),outv.view(torch.int32))
    dump(RUN/'SMOKE.json',dict(status='complete',checks=checks,ties_nan_inf_signed_zero=True,nondefault_stream=True))

def worker(variant,repeat,kind):
    import torch,numpy as np
    from baseline.partition_ablation.common import load_data
    setup();x,q,gt,ids,meta=load_data();del q,gt
    gx=torch.from_numpy(x).cuda();initial=gx[torch.from_numpy(ids).cuda()];del x
    fit(gx[:521],gx[:8],variant,max_iters=2)
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    extra={};name=f'{variant}_{repeat}' if kind=='formal' else variant+'_audit' if kind=='audit' else variant+'_trace'
    if kind=='formal':
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        c,l,o,n,info=fit(gx,initial,variant);torch.cuda.synchronize()
        extra=dict(partition_s=time.perf_counter()-start,active_peak=torch.cuda.max_memory_allocated(),reserved_peak=torch.cuda.max_memory_reserved())
    elif kind=='audit':
        a=factory(gx,'anisotropic',2000,variant='current');b=factory(gx,'anisotropic',2000,variant=variant)
        ca=initial.clone();cb=initial.clone();rows=[];shifts=[]
        for it in range(100):
            la,va=a.assign(ca);lb,vb=b.assign(cb)
            assert torch.equal(la,lb) and torch.equal(va,vb),(it,'assignment')
            old=ca.clone();a.update(la,ca);b.update(lb,cb)
            assert torch.equal(ca,cb),(it,'center')
            for key in ('gram','vector','weight'):assert torch.equal(getattr(a,key),getattr(b,key)),(it,key)
            shift=float((ca-old).norm());shifts.append(shift);rows.append(dict(iteration=it+1,exact=True))
            if shift<1e-5:break
        la,va=a.assign(ca);lb,vb=b.assign(cb);assert torch.equal(la,lb) and torch.equal(va,vb)
        c,l=cb,lb;o=torch.argsort(l);n=torch.bincount(l,minlength=2000);info=dict(shifts=shifts,iterations=len(shifts));extra['rows']=rows
    else:
        b=factory(gx,'anisotropic',2000,variant=variant);c=initial.clone();shifts=[];samples=[]
        for it in range(1,101):
            prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) if it in (1,21,50,100) else None
            if prof:prof.__enter__()
            with torch.profiler.record_function('center/assignment'):l,_=b.assign(c)
            old=c.clone()
            with torch.profiler.record_function('center/update'):b.update(l,c)
            with torch.profiler.record_function('center/convergence'):shift=float((c-old).norm())
            shifts.append(shift);torch.cuda.synchronize()
            if prof:
                prof.__exit__(None,None,None);samples.append(dict(iteration=it,**attribute(prof,CACHE/f'{variant}_{it}.json')))
            if shift<1e-5:break
        l,_=b.assign(c);o=torch.argsort(l);n=torch.bincount(l,minlength=2000);info=dict(shifts=shifts,iterations=len(shifts));extra['samples']=samples
    h=hashes(c,l,o,n,info['shifts'])
    ref=json.loads((ROOT/'V100/index_build_optimization/20261201_center_solve_workspace/b256_0.json').read_text())
    exact=all(h[k]==ref[k] for k in h) if variant!='ordinary' else None
    result=dict(status='complete' if exact is not False else 'correctness_failed',variant=variant,kind=kind,input=meta,implementation=info,exact_previous=exact,**h,**extra)
    dump(RUN/f'{name}.json',result);assert exact is not False
    np.savez(CACHE/f'{name}.npz',centers=c.cpu().numpy(),labels=l.cpu().numpy())
    print(name,result.get('partition_s'),exact,flush=True)

def sources():
    base=json.loads((ROOT/'V100/index_build_optimization/20261201_partition_reprofile/SOURCE_LOCK.json').read_text())
    paths=set(base)|{str(p.relative_to(ROOT)) for p in (ROOT/'baseline/assignment_layout_v2').iterdir() if p.suffix in ('.py','.cu')}
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(paths)}

def queue(gpu):
    import fcntl
    from baseline.rabitq_comparison.gpu import NVML
    lock=(RUN/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen=sources();dump(RUN/'SOURCE_LOCK.json',frozen)
    assert json.loads((RUN/'SMOKE.json').read_text())['status']=='complete'
    for p in frozen:
        out=CACHE/'source'/p;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((ROOT/p).read_bytes())
    nv=NVML();state=nv.state(gpu);prefix=ROOT/'.conda/envs/TCR'
    dump(RUN/'ENVIRONMENT.json',dict(device=state,git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=state['uuid'],CUDA_HOME=str(prefix),TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    env['PATH']=str(prefix/'bin')+':'+env.get('PATH','')
    variants=('current','store2d','warp','hybrid','ordinary')
    jobs=[(v,0,'audit') for v in variants[1:4]]+[(v,r,'formal') for r in range(3) for v in (variants if r!=1 else variants[::-1])]+[(v,0,'trace') for v in variants[:4]]
    done=[]
    for variant,repeat,kind in jobs:
        name=f'{variant}_{repeat}' if kind=='formal' else variant+'_audit' if kind=='audit' else variant+'_trace'
        assert not (RUN/f'{name}.json').exists()
        while not nv.idle(gpu):
            dump(RUN/'PROGRESS.json',dict(status='waiting_for_gpu',job=name,completed=done));time.sleep(10)
        assert sources()==frozen
        with (RUN/f'{name}.log').open('x') as log,(RUN/f'{name}.gpu.jsonl').open('x') as mon:
            child=subprocess.Popen([str(prefix/'bin/python'),'-m','baseline.assignment_layout_v2.run','worker','--variant',variant,'--repeat',str(repeat),'--kind',kind],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            dump(RUN/'PROGRESS.json',dict(status='running',job=name,pid=child.pid,completed=done,gpu=gpu))
            contaminated=False
            while child.poll() is None:
                state=nv.state(gpu);state['epoch']=time.time();mon.write(json.dumps(state)+'\n');mon.flush()
                if any(p['pid']!=child.pid for p in state['processes']):
                    contaminated=True;child.terminate();child.wait();break
                time.sleep(.5)
        if child.returncode or contaminated:
            dump(RUN/'PROGRESS.json',dict(status='failed',job=name,completed=done,returncode=child.returncode));raise RuntimeError(name)
        assert sources()==frozen;done.append(name)
    dump(RUN/'PROGRESS.json',dict(status='complete',completed=done,gpu=gpu))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','worker','queue']);p.add_argument('--gpu',type=int,default=5)
    p.add_argument('--variant',choices=['current','store2d','warp','hybrid','ordinary'],default='warp');p.add_argument('--repeat',type=int,default=0)
    p.add_argument('--kind',choices=['formal','trace','audit'],default='formal');a=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    if a.action=='smoke':smoke()
    elif a.action=='queue':queue(a.gpu)
    else:worker(a.variant,a.repeat,a.kind)
