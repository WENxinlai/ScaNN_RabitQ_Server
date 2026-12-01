"""Confirmed whole-partition profiling; unmodified formal fit and detached queue."""
import argparse,gc,hashlib,json,os,subprocess,time
from pathlib import Path
from unittest.mock import patch
ROOT=Path('/home/lwx')
RUN=ROOT/'V100/index_build_optimization/20261201_partition_reprofile'
CACHE=ROOT/'.cache/center_update_profile/20261201_partition_reprofile'
MODES=('ordinary','spherical','anisotropic')
SELECTED=(1,2,5,21,50,100)


def dump(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)


def setup():
    from baseline.center_update_profile.run import setup as init
    from baseline.center_update_profile.fused import load_ops
    init();load_ops()


def factory(x,method,k,threshold=.1,recorder=None):
    from baseline.partition_ablation.controlled import make_builder
    from baseline.center_update_profile.run import new_builder
    from baseline.center_update_profile.solve_workspace import SolveWorkspaceBuilder
    from baseline.partition_profile.instrument import DetailedBuilder
    if method!='anisotropic':return make_builder(x,method,k,threshold)
    b=new_builder(x,DetailedBuilder if recorder else SolveWorkspaceBuilder)
    b.linear_batch=256;b.reuse_workspace=False
    if recorder:b.recorder=recorder
    return b


def fit(x,c,mode):
    from baseline.partition_ablation import controlled
    if mode!='anisotropic':return controlled.fit(x,c,mode)
    with patch.object(controlled,'make_builder',factory):return controlled.fit(x,c,mode)


def hashes(c,l,o,n,shifts):
    import numpy as np
    from baseline.partition_ablation.common import sha
    return dict(centers_sha256=sha(c.cpu().numpy()),labels_sha256=sha(l.cpu().numpy()),
        order_sha256=sha(o.cpu().numpy()),counts_sha256=sha(n.cpu().numpy()),
        shifts_sha256=sha(np.asarray(shifts,dtype=np.float64)))


def attribute(prof,path):
    prof.export_chrome_trace(str(path))
    events=json.loads(path.read_text())['traceEvents']
    scopes=[e for e in events if e.get('cat')=='user_annotation' and e['name'].startswith('center/')]
    launches={e['args']['correlation']:e for e in events if e.get('cat')=='cuda_runtime' and 'correlation' in e.get('args',{})}
    phases={};missing=0
    for e in events:
        if e.get('cat')!='kernel':continue
        launch=launches.get(e.get('args',{}).get('correlation'));owners=[]
        if launch:
            owners=[s for s in scopes if s['pid']==launch['pid'] and s['tid']==launch['tid'] and s['ts']<=launch['ts']<=s['ts']+s['dur']]
        else:missing+=1
        owner=min(owners,key=lambda s:s['dur'])['name'][7:] if owners else 'unscoped'
        row=phases.setdefault(owner,dict(kernel_ms=0.,launches=0));row['kernel_ms']+=e['dur']/1000;row['launches']+=1
    assert phases
    return dict(phases=phases,kernel_ms=sum(r['kernel_ms'] for r in phases.values()),
        launches=sum(r['launches'] for r in phases.values()),missing_launch_correlation=missing,trace=str(path))


def diagnostic(x,initial,mode,trace=False):
    import torch
    from baseline.partition_profile.instrument import Recorder
    rec=Recorder(events=not trace);rows=[];samples=[];shifts=[]
    with rec.stage('initialization'):
        c=initial.clone();b=factory(x,mode,len(c),recorder=rec if mode=='anisotropic' else None)
    torch.cuda.synchronize();initial_stages=rec.collect()
    for it in range(1,101):
        prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) if trace and it in SELECTED else None
        if prof:prof.__enter__()
        start=time.perf_counter()
        with rec.stage('assignment'):labels,_=b.assign(c)
        with rec.stage('center_clone'):old=c.clone()
        with rec.stage('update'):c=b.update(labels,c)
        with rec.stage('convergence'):shift=float((c-old).norm())
        torch.cuda.synchronize();wall=time.perf_counter()-start
        if prof:
            prof.__exit__(None,None,None)
            samples.append(dict(iteration=it,**attribute(prof,CACHE/f'{mode}_iter{it}.json')))
        stages=rec.collect();shifts.append(shift)
        rows.append(dict(iteration=it,wall_s=wall,shift=shift,stages=stages,
            recomputed_centers=getattr(b,'recomputed_centers',len(c)),**getattr(b,'last_update',{})))
        if shift<1e-5:break
    with rec.stage('final_assignment'):labels,_=b.assign(c)
    with rec.stage('inverted_lists'):
        order=torch.argsort(labels);counts=torch.bincount(labels,minlength=len(c))
    torch.cuda.synchronize();final_stages=rec.collect()
    return c,labels,order,counts,dict(iterations=len(shifts),shifts=shifts,fallbacks=b.fallbacks),dict(
        rows=rows,samples=samples,initial_stages=initial_stages,final_stages=final_stages)


def smoke():
    import torch
    from baseline.partition_profile.instrument import Recorder
    setup();torch.manual_seed(100);checks=[]
    for d in (128,200,512):
        x=torch.nn.functional.normalize(torch.randn(521,d,device='cuda'),dim=1)
        a=factory(x,'anisotropic',73);rec=Recorder();b=factory(x,'anisotropic',73,recorder=rec)
        ca=x[:73].clone();cb=ca.clone()
        for it in range(4):
            la,va=a.assign(ca);lb,vb=b.assign(cb)
            assert torch.equal(la,lb) and torch.equal(va,vb)
            a.update(la,ca);b.update(lb,cb);torch.cuda.synchronize();rec.collect()
            assert torch.equal(ca,cb)
            for name in ('gram','vector','weight'):assert torch.equal(getattr(a,name),getattr(b,name))
        checks.append(dict(d=d,exact=True,iterations=4))
    b=factory(x,'anisotropic',73,recorder=rec);cb=x[:73].clone()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        with rec.stage('assignment'):lb,_=b.assign(cb)
        with rec.stage('update'):b.update(lb,cb)
        torch.cuda.synchronize()
    audit=attribute(prof,CACHE/'smoke_trace.json');assert audit['missing_launch_correlation']==0
    assert 'assignment_mm' in audit['phases'] and 'cholesky' in audit['phases']
    dump(RUN/'SMOKE.json',dict(status='complete',checks=checks,attribution=audit))


def worker(mode,repeat,kind):
    import torch,numpy as np
    from baseline.partition_ablation.common import load_data
    setup();x,q,gt,ids,meta=load_data();del q,gt
    gx=torch.from_numpy(x).cuda();initial=gx[torch.from_numpy(ids).cuda()];del x
    # Exercise production operations before timing, excluding import/JIT.
    from baseline.partition_ablation import controlled
    if mode=='anisotropic':
        with patch.object(controlled,'make_builder',factory):controlled.fit(gx[:521],gx[:8],mode,max_iters=2)
    else:controlled.fit(gx[:521],gx[:8],mode,max_iters=2)
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    name=f'{mode}_{repeat}' if kind=='formal' else f'{mode}_{kind}'
    out=RUN/f'{name}.json';assert not out.exists()
    if kind=='formal':
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        c,l,o,n,info=fit(gx,initial,mode);torch.cuda.synchronize()
        extra=dict(partition_s=time.perf_counter()-start,active_peak=torch.cuda.max_memory_allocated(),reserved_peak=torch.cuda.max_memory_reserved())
    else:c,l,o,n,info,extra=diagnostic(gx,initial,mode,trace=kind=='trace')
    assert len(l)==1000000 and int(n.sum())==1000000 and int(l.min())>=0 and int(l.max())<2000
    assert bool(torch.isfinite(c).all())
    h=hashes(c,l,o,n,info['shifts'])
    result=dict(status='complete',mode=mode,kind=kind,repeat=repeat,input=meta,implementation=info,**h,**extra)
    if mode=='anisotropic':
        ref=json.loads((ROOT/'V100/index_build_optimization/20261201_center_solve_workspace/b256_0.json').read_text())
        result['exact_previous']=all(h[k]==ref[k] for k in h)
        if not result['exact_previous']:
            result['status']='correctness_failed';dump(out,result);raise AssertionError('Changed anisotropic output')
    # Record native FP32 atomic variation for mean-based methods, not numerical equivalence claims.
    cp,lp=c.cpu().numpy(),l.cpu().numpy();ref= CACHE/f'{mode}_0.npz'
    if ref.exists():
        with np.load(ref) as z:
            result['variation_vs_repeat0']=dict(label_difference_fraction=float(np.mean(lp!=z['labels'])),
                center_max_abs=float(np.max(np.abs(cp-z['centers']))))
    np.savez(CACHE/f'{name}.npz',centers=cp,labels=lp)
    dump(out,result);print(name,result.get('partition_s'),result.get('exact_previous'),flush=True)


def sources():
    locked=json.loads((ROOT/'V100/index_build_optimization/20261201_center_solve_workspace/SOURCE_LOCK.json').read_text())
    paths=set(locked)|{str(f.relative_to(ROOT)) for f in (ROOT/'baseline/partition_profile').glob('*.py')}
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(paths)}


def queue(gpu):
    import fcntl
    from baseline.rabitq_comparison.gpu import NVML
    lock=(RUN/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen=sources();dump(RUN/'SOURCE_LOCK.json',frozen)
    assert json.loads((RUN/'SMOKE.json').read_text())['status']=='complete'
    for p in frozen:
        dest=CACHE/'source'/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/p).read_bytes())
    nv=NVML();state=nv.state(gpu);prefix=ROOT/'.conda/envs/TCR'
    dump(RUN/'ENVIRONMENT.json',dict(device=state,git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=state['uuid'],CUDA_HOME=str(prefix),TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    env['PATH']=str(prefix/'bin')+':'+env.get('PATH','')
    jobs=[(m,r,'formal') for r in range(3) for m in (MODES if r!=1 else tuple(reversed(MODES)))]
    jobs += [(m,0,kind) for kind in ('diagnostic','trace') for m in MODES]
    done=[]
    for mode,repeat,kind in jobs:
        name=f'{mode}_{repeat}' if kind=='formal' else f'{mode}_{kind}'
        assert not (RUN/f'{name}.json').exists(),'Archive old run before restarting'
        while not nv.idle(gpu):
            dump(RUN/'PROGRESS.json',dict(status='waiting_for_gpu',job=name,completed=done));time.sleep(10)
        assert sources()==frozen
        cmd=[str(prefix/'bin/python'),'-m','baseline.partition_profile.run','worker','--mode',mode,'--repeat',str(repeat),'--kind',kind]
        with (RUN/f'{name}.log').open('x') as log,(RUN/f'{name}.gpu.jsonl').open('x') as mon:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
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
    p.add_argument('--mode',choices=MODES,default='anisotropic');p.add_argument('--repeat',type=int,default=0)
    p.add_argument('--kind',choices=['formal','diagnostic','trace'],default='formal');a=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    if a.action=='smoke':smoke()
    elif a.action=='queue':queue(a.gpu)
    else:worker(a.mode,a.repeat,a.kind)
