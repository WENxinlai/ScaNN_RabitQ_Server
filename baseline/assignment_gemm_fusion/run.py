"""Fixed-reference-input assignment experiment; restore cost excluded explicitly."""
import argparse,hashlib,json,os,subprocess,time,gc,statistics
from pathlib import Path
from baseline.partition_profile.run import dump,hashes,attribute
ROOT=Path('/home/lwx');RUN=ROOT/'V100/index_build_optimization/20261202_assignment_gemm_fusion'
CACHE=ROOT/'.cache/center_update_profile/20261202_assignment_gemm_fusion'
MODES=('cublas','separate','fused')

def setup():
    from baseline.assignment_layout_v2.run import setup as init
    from .adapter import load_ops
    init();load_ops()

def smoke():
    import torch
    from .adapter import load_ops
    from baseline.assignment_layout_v2.fused import load_ops as store
    setup();torch.manual_seed(100);checks=[]
    for n,w,d in [(1,1,1),(67,73,200),(131,257,128),(19,65,512),(71,17,203)]:
        x=torch.nn.functional.normalize(torch.randn(n,d,device='cuda'),dim=1)
        c=torch.nn.functional.normalize(torch.randn(w,d,device='cuda'),dim=1)
        xn=x.norm(dim=1).square();cn=c.norm(dim=1).square();eta=torch.full((n,),2.010101,device='cuda')
        cols=torch.arange(w,device='cuda')*2;k=w*2+1
        dots=torch.empty((n,w),device='cuda');a=torch.full((n,k),float('inf'),device='cuda');b=a.clone()
        args=(x,c,xn,cn,eta,cols)
        load_ops().run(*args,dots,False);store().store(dots,xn,cn,eta,cols,a)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):load_ops().run(*args,b,True)
        torch.cuda.current_stream().wait_stream(stream)
        assert torch.equal(a.view(torch.int32),b.view(torch.int32))
        dot64=x.double()@c.double().T
        err=float((dots.double()-dot64).abs().max())
        assert err<2e-5,err
        checks.append(dict(n=n,w=w,d=d,separate_fused_exact=True,dot_max_abs_error_fp64=err))
        empty=torch.empty((0,d),device='cuda');no_cols=cols[:0]
        load_ops().run(x,empty,xn,cn[:0],eta,no_cols,b,True)
        assert torch.equal(a.view(torch.int32),b.view(torch.int32))
    dump(RUN/'SMOKE.json',dict(status='passed',checks=checks,sparse_and_empty_columns=True,nondefault_stream=True))

def full_compare(a,b):
    import torch
    count=torch.zeros((),device=a.device,dtype=torch.int64)
    total=torch.zeros((),device=a.device,dtype=torch.float64);maximum=torch.zeros((),device=a.device)
    for i in range(0,len(a),4096):
        x,y=a[i:i+4096],b[i:i+4096]
        count+=(x.view(torch.int32)!=y.view(torch.int32)).sum()
        err=x-y;maximum=torch.maximum(maximum,err.abs().max());total+=err.double().square().sum()
    return dict(bitwise_different_elements=int(count),max_abs_error=float(maximum),rmse=float((total/a.numel()).sqrt()))

def cache_sha(x):
    h=hashlib.sha256()
    for i in range(0,len(x),8192):h.update(x[i:i+8192].cpu().numpy().tobytes())
    return h.hexdigest()

def numeric_sample(b,c,old,working):
    import torch
    from .adapter import load_ops
    from baseline.assignment_layout_v2.fused import load_ops as store
    changed=torch.arange(len(c),device=c.device) if old is None else torch.nonzero((c!=old).any(1)).flatten()
    gen=torch.Generator(device='cpu').manual_seed(100)
    rows=torch.randperm(len(b.x),generator=gen)[:1024].to(c.device)
    x=b.x[rows];centers=c[changed];xn=b.normsq[rows];eta=b.eta[rows];cn=centers.norm(dim=1).square()
    dots=torch.empty((len(rows),len(changed)),device=c.device);cols=torch.arange(len(changed),device=c.device)
    load_ops().run(x,centers,xn,cn,eta,cols,dots,False)
    ref=torch.empty_like(dots)
    # Preserve cuBLAS's original 4096-row shape even for sampled rows.
    for start in range(0,len(b.x),b.batch_size):
        local=torch.nonzero((rows>=start)&(rows<start+b.batch_size)).flatten()
        if len(local):
            tile=b.x[start:start+b.batch_size]@centers.T
            ref[local]=tile[rows[local]-start]
    exact=x.double()@centers.double().T
    z=exact;s=xn.double()[:,None];v=cn.double()[None,:];h=eta.double().reshape(-1,1)
    p=(s-z).square()/s.clamp_min(1e-8);loss64=h*p+(s+v-2*z-p)
    results={}
    for name,d in [('cublas',ref),('custom',dots)]:
        out=b.loss_cache[rows][:,changed] if name=='cublas' else working[rows][:,changed]
        e=d.double()-exact;le=out.double()-loss64
        results[name]=dict(dot_rmse=float(e.square().mean().sqrt()),dot_max_abs=float(e.abs().max()),loss_rmse=float(le.square().mean().sqrt()),loss_max_abs=float(le.abs().max()))
    return dict(rows=1024,changed_centers=len(changed),norms_weights='fixed FP32 operands cast to FP64',results=results)

def snapshot(b,c,old_cache,old_centers,labels,losses,it):
    import torch
    from .adapter import GemmBuilder,load_ops
    from baseline.assignment_layout_v2.fused import LayoutBuilder
    working=torch.empty_like(old_cache);builders={}
    for mode in MODES:
        obj=(LayoutBuilder if mode=='cublas' else GemmBuilder).__new__(LayoutBuilder if mode=='cublas' else GemmBuilder)
        obj.__dict__.update(b.__dict__);obj.loss_cache=working
        obj.assignment_variant='store2d';obj.gemm_variant=mode;obj.gemm_ops=load_ops();builders[mode]=obj
    def reset(obj):
        working.copy_(old_cache);obj.cached_centers=None if old_centers is None else old_centers.clone()
        # The persistent cache must be used even at first iteration: force all
        # columns changed using a sentinel center array (finite inputs expected).
        if old_centers is None:obj.cached_centers=torch.full_like(c,float('inf'))
        torch.cuda.synchronize()
    quality={};custom_sha=None
    for mode,obj in builders.items():
        reset(obj);l,v=obj.assign(c);torch.cuda.synchronize()
        q=full_compare(working,b.loss_cache);q['different_labels']=int((l!=labels).sum());q['loss_vector']=full_compare(v,losses)
        q['cache_sha256']=cache_sha(working)
        if mode=='cublas':assert q['bitwise_different_elements']==0 and q['different_labels']==0
        if mode=='separate':custom_sha=q['cache_sha256'];custom_labels=l.clone();custom_losses=v.clone()
        if mode=='fused':
            q['exact_separate']=q['cache_sha256']==custom_sha and torch.equal(l,custom_labels) and torch.equal(v.view(torch.int32),custom_losses.view(torch.int32))
            assert q['exact_separate']
        quality[mode]=q
    del l,v,custom_labels,custom_losses
    numeric=numeric_sample(b,c,old_centers,working)
    times={mode:[] for mode in MODES}
    for obj in builders.values():
        for _ in range(2):reset(obj);l,v=obj.assign(c);del l,v
    for direction,order in [('forward',MODES),('reverse',MODES[::-1])]:
        for repeat in range(5):
            for mode in order:
                obj=builders[mode];reset(obj);start=time.perf_counter();l,v=obj.assign(c);torch.cuda.synchronize()
                elapsed=time.perf_counter()-start;del l,v
                times[mode].append(dict(direction=direction,repeat=repeat,seconds=elapsed))
    diagnostics={}
    for mode,obj in builders.items():
        reset(obj);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated();l,v=obj.assign(c);torch.cuda.synchronize()
        mem=dict(active_before=base,active_peak=torch.cuda.max_memory_allocated(),reserved_peak=torch.cuda.max_memory_reserved(),dynamic_peak_above_before=torch.cuda.max_memory_allocated()-base,
            diagnostic_snapshot_bytes=old_cache.numel()*old_cache.element_size()+b.loss_cache.numel()*b.loss_cache.element_size(),working_cache_bytes=working.numel()*working.element_size())
        del l,v;reset(obj)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.profiler.record_function('center/assignment'):l,v=obj.assign(c)
            torch.cuda.synchronize()
        diagnostics[mode]=dict(memory=mem,trace=attribute(prof,CACHE/f'{mode}_{it}.json'));del l,v
    changed=len(c) if old_centers is None else int((c!=old_centers).any(1).sum())
    result=dict(status='complete',iteration=it,changed_centers=changed,quality=quality,fp64=numeric,trials=times,diagnostics=diagnostics)
    dump(RUN/f'iteration_{it}.json',result)
    print(it,changed,{m:statistics.median(t['seconds'] for t in ts) for m,ts in times.items()},flush=True)
    return result

def worker():
    import torch,numpy as np
    from baseline.partition_ablation.common import load_data
    from baseline.assignment_layout_v2.run import factory
    setup();x,q,gt,ids,meta=load_data();del q,gt
    gx=torch.from_numpy(x).cuda();c=gx[torch.from_numpy(ids).cuda()];del x
    b=factory(gx,'anisotropic',2000,variant='store2d');shifts=[];snapshots=[]
    for it in range(1,101):
        if it in (1,21,50,100):
            old_cache=b.loss_cache.clone() if b.loss_cache is not None else torch.full((len(gx),len(c)),float('inf'),device='cuda')
            old_centers=b.cached_centers.clone() if b.cached_centers is not None else None
        l,v=b.assign(c)
        if it in (1,21,50,100):
            dump(RUN/'PROGRESS.json',dict(status='running',iteration=it,completed=snapshots))
            snapshot(b,c,old_cache,old_centers,l,v,it);snapshots.append(it);del old_cache,old_centers
            gc.collect();torch.cuda.empty_cache()
        old=c.clone();b.update(l,c);shifts.append(float((c-old).norm()));del v
        if shifts[-1]<1e-5:break
    l,_=b.assign(c);order=torch.argsort(l);counts=torch.bincount(l,minlength=2000)
    h=hashes(c,l,order,counts,shifts)
    ref=json.loads((ROOT/'V100/index_build_optimization/20261201_center_solve_workspace/b256_0.json').read_text())
    exact=all(h[k]==ref[k] for k in h);assert exact
    dump(RUN/'TRAJECTORY.json',dict(status='complete',input=meta,iterations=len(shifts),snapshots=snapshots,exact_previous=exact,**h))
    dump(RUN/'PROGRESS.json',dict(status='complete',completed=snapshots))

def sources():
    base=json.loads((ROOT/'V100/index_build_optimization/20261202_assignment_layout_v2/SOURCE_LOCK.json').read_text())
    paths=set(base)|{str(p.relative_to(ROOT)) for p in (ROOT/'baseline/assignment_gemm_fusion').iterdir() if p.suffix in ('.py','.cu')}
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(paths)}

def queue(gpu):
    import fcntl
    from baseline.rabitq_comparison.gpu import NVML
    lock=(RUN/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((RUN/'SMOKE.json').read_text())['status']=='passed'
    frozen=sources();dump(RUN/'SOURCE_LOCK.json',frozen)
    for p in frozen:
        out=CACHE/'source'/p;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((ROOT/p).read_bytes())
    nv=NVML()
    while not nv.idle(gpu):dump(RUN/'PROGRESS.json',dict(status='waiting_for_gpu'));time.sleep(10)
    state=nv.state(gpu);dump(RUN/'ENVIRONMENT.json',dict(device=state,git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    env=os.environ.copy();prefix=ROOT/'.conda/envs/TCR';env.update(CUDA_VISIBLE_DEVICES=state['uuid'],CUDA_HOME=str(prefix),TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1');env['PATH']=str(prefix/'bin')+':'+env.get('PATH','')
    with (RUN/'worker.log').open('x') as log,(RUN/'worker.gpu.jsonl').open('x') as mon:
        child=subprocess.Popen([str(prefix/'bin/python'),'-m','baseline.assignment_gemm_fusion.run','worker'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        while child.poll() is None:
            state=nv.state(gpu);state['epoch']=time.time();mon.write(json.dumps(state)+'\n');mon.flush()
            if any(p['pid']!=child.pid for p in state['processes']):child.terminate();child.wait();raise RuntimeError('foreign GPU process')
            time.sleep(.5)
    if child.returncode:dump(RUN/'PROGRESS.json',dict(status='failed',returncode=child.returncode));raise RuntimeError('worker failed')
    assert sources()==frozen
    dump(RUN/'QUEUE_AUDIT.json',dict(status='passed',source_hashes=True,single_gpu=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','worker','queue']);p.add_argument('--gpu',type=int,default=5);a=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    if a.action=='smoke':smoke()
    elif a.action=='worker':worker()
    else:queue(a.gpu)
