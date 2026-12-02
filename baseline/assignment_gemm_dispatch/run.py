"""Approved full-partition observations with explicit floating-point drift audits."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np
import torch
from baseline.partition_profile.run import dump, hashes
from baseline.partition_ablation import controlled
from baseline.partition_ablation.common import load_data
from baseline.assignment_gemm_fusion.run import setup
from baseline.assignment_gemm_fusion.adapter import GemmBuilder
from baseline.assignment_layout_v2.fused import LayoutBuilder
from baseline.center_update_profile.run import new_builder
from .adapter import DispatchBuilder

ROOT = Path('/home/lwx')
RUN = ROOT/'V100/index_build_optimization/20261202_assignment_gemm_dispatch'
CACHE = ROOT/'.cache/center_update_profile/20261202_assignment_gemm_dispatch'
MODES = ('cublas', 'fused', 'tail', 'hybrid', 'ordinary')
ORIGINAL_FACTORY = controlled.make_builder


def factory(x, method, k, threshold=.1, mode='cublas'):
    if mode == 'ordinary':
        return ORIGINAL_FACTORY(x, 'ordinary', k, threshold)
    cls = LayoutBuilder if mode == 'cublas' else GemmBuilder if mode == 'fused' else DispatchBuilder
    b = new_builder(x, cls)
    b.linear_batch = 256
    b.reuse_workspace = False
    b.assignment_variant = 'store2d'
    b.gemm_variant = 'fused'
    if mode in ('tail', 'hybrid'):
        b.policy = mode
    return b


def fit(x, c, mode, max_iters=100):
    with patch.object(controlled, 'make_builder', lambda *a, **kw: factory(*a, **kw, mode=mode)):
        return controlled.fit(x, c, 'ordinary' if mode == 'ordinary' else 'anisotropic', max_iters=max_iters)


def difference(a, b):
    delta = a-b
    return dict(bitwise_equal=bool(torch.equal(a.view(torch.int32), b.view(torch.int32))),
                max_abs=float(delta.abs().max()), rmse=float(delta.double().square().mean().sqrt()))


def smoke():
    setup()
    torch.manual_seed(100)
    checks = []
    for n, k in ((257, 17), (8257, 47), (8192, 47)):
        x = torch.nn.functional.normalize(torch.randn(n, 200, device='cuda'), dim=1)
        c = x[:k].clone()
        # Use the independent old implementations as per-block oracles.
        reference = factory(x, 'anisotropic', k, mode='cublas')
        custom = factory(x, 'anisotropic', k, mode='fused')
        tail = factory(x, 'anisotropic', k, mode='tail')
        hybrid = factory(x, 'anisotropic', k, mode='hybrid')
        hybrid.fusion_max_centers = 32
        for step, changes in enumerate((list(range(k)), [], list(range(min(k, 31))), list(range(min(k, 32))), list(range(min(k, 33))))):
            if step:
                c[changes] += .001
            lr, vr = reference.assign(c)
            lc, vc = custom.assign(c)
            lt, vt = tail.assign(c)
            lh, vh = hybrid.assign(c)
            end = n//4096*4096
            expected = custom.loss_cache.clone()
            expected[end:] = reference.loss_cache[end:]
            assert torch.equal(expected.view(torch.int32), tail.loss_cache.view(torch.int32))
            # Cached values from previous branches persist; validate updated columns.
            if changes:
                cols = torch.tensor(changes, device='cuda')
                expected_updated = expected if len(changes) <= 32 else reference.loss_cache
                assert torch.equal(hybrid.loss_cache[:, cols].view(torch.int32), expected_updated[:, cols].view(torch.int32))
            assert torch.isfinite(vt).all() and torch.isfinite(vh).all()
            checks.append(dict(n=n,k=k,step=step,changed=len(changes),tail_matches_block_oracle=True,
                               hybrid_updated_columns_exact=True,hybrid_route=hybrid.last_route))
    # Small complete trajectories exercise the inherited center-update solver.
    for mode in ('fused', 'tail', 'hybrid'):
        c,l,o,n,info = fit(x[:521], x[:17], mode, max_iters=4)
        assert torch.isfinite(c).all() and l.min()>=0 and l.max()<17 and int(n.sum())==521
    dump(RUN/'SMOKE.json', dict(status='passed',checks=checks,small_trajectories=3))


def objective(x,c,l):
    from scann_indexing import compute_eta
    eta = compute_eta(x, .1).reshape(-1)
    total = torch.zeros((),device=x.device,dtype=torch.float64)
    for start in range(0,len(x),4096):
        a=x[start:start+4096].double()
        z=c[l[start:start+4096]].double()
        s=a.square().sum(1).clamp_min(1e-8)
        dot=(a*z).sum(1)
        parallel=(s-dot).square()/s
        loss=eta[start:start+4096].double()*parallel+((a-z).square().sum(1)-parallel)
        total+=loss.sum()
    return float(total)


def audit(x, initial, mode):
    a=factory(x,'anisotropic',2000,mode='cublas')
    b=factory(x,'anisotropic',2000,mode=mode)
    ca=initial.clone();cb=initial.clone();rows=[];sa=[];sb=[];active_a=True;active_b=True
    for it in range(1,101):
        la,va=a.assign(ca);lb,vb=b.assign(cb)
        row=dict(iteration=it,assignment_different_labels=int((la!=lb).sum()),
                 loss=difference(va,vb),reference_changed=a.recomputed_centers,
                 candidate_changed=b.recomputed_centers,route=getattr(b,'last_route','fused'),
                 reference_active=active_a,candidate_active=active_b)
        if active_a:
            old=ca.clone();ca=a.update(la,ca);sa.append(float((ca-old).norm()));active_a=sa[-1]>=1e-5
        if active_b:
            old=cb.clone();cb=b.update(lb,cb);sb.append(float((cb-old).norm()));active_b=sb[-1]>=1e-5
        row['centers']=difference(ca,cb)
        row['statistics']={key:difference(getattr(a,key),getattr(b,key)) for key in ('gram','vector','weight')}
        assert torch.isfinite(ca).all() and torch.isfinite(cb).all()
        rows.append(row)
        if not active_a and not active_b:
            break
    la,va=a.assign(ca);lb,vb=b.assign(cb)
    result=dict(rows=rows,reference_iterations=len(sa),candidate_iterations=len(sb),
                final_labels_different=int((la!=lb).sum()),final_loss=difference(va,vb),final_centers=difference(ca,cb),
                reference_objective_fp64=objective(x,ca,la),candidate_objective_fp64=objective(x,cb,lb))
    return cb,lb,torch.argsort(lb),torch.bincount(lb,minlength=2000),dict(shifts=sb,iterations=len(sb)),result


def worker(mode,repeat,kind):
    setup();x,q,gt,ids,meta=load_data();del q,gt
    gx=torch.from_numpy(x).cuda();initial=gx[torch.from_numpy(ids).cuda()];del x
    fit(gx[:521],gx[:17],mode,max_iters=2)
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    if kind=='formal':
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        c,l,o,n,info=fit(gx,initial,mode);torch.cuda.synchronize()
        extra=dict(partition_s=time.perf_counter()-start,active_peak=torch.cuda.max_memory_allocated(),reserved_peak=torch.cuda.max_memory_reserved())
        extra['objective_fp64']=objective(gx,c,l)
    else:
        c,l,o,n,info,extra=audit(gx,initial,mode)
    assert torch.isfinite(c).all() and int(n.sum())==len(gx) and l.min()>=0 and l.max()<len(c)
    h=hashes(c,l,o,n,info['shifts'])
    ref=json.loads((ROOT/'V100/index_build_optimization/20261201_center_solve_workspace/b256_0.json').read_text())
    exact=all(h[key]==ref[key] for key in h) if mode!='ordinary' else None
    name=f'{mode}_{repeat}' if kind=='formal' else f'{mode}_audit'
    np.savez(CACHE/f'{name}.npz',centers=c.cpu().numpy(),labels=l.cpu().numpy())
    dump(RUN/f'{name}.json',dict(status='complete',mode=mode,kind=kind,input=meta,implementation=info,
                               exact_previous=exact,**h,**extra))
    print(name,extra.get('partition_s'),exact,flush=True)


def quality():
    """Untimed, common FP32 routing; coverage is not measured ANN Recall/QPS."""
    setup();x,q,gt,ids,meta=load_data();del x,ids
    gq=torch.from_numpy(q).cuda();gg=torch.from_numpy(gt[:,:10].astype(np.int64)).cuda()
    hist=json.loads((ROOT/'V100/index_build_optimization/20260922/T2I.json').read_text())['methods']['cuda_cached_fused']['measurements']
    results=[];reference={}
    for mode in MODES[:4]:
        for repeat in range(3):
            saved=json.loads((RUN/f'{mode}_{repeat}.json').read_text())
            # Same final centers and labels imply identical quality with fixed evaluator.
            key=(saved['centers_sha256'],saved['labels_sha256'])
            if key in reference:
                results.append(dict(mode=mode,repeat=repeat,reused_identical_partition=reference[key]));continue
            p=np.load(CACHE/f'{mode}_{repeat}.npz')
            c=torch.from_numpy(p['centers']).cuda();l=torch.from_numpy(p['labels']).cuda()
            counts=torch.bincount(l,minlength=2000)
            points=[]
            for batch in (1000,10000):
                score=gq[:batch]@c.T
                order=torch.argsort(score,dim=1,descending=True,stable=True)
                rank=torch.empty_like(order).scatter_(1,order,torch.arange(2000,device='cuda').expand(batch,-1))
                gt_rank=rank.gather(1,l[gg[:batch]])
                scan=counts[order].cumsum(1).float()
                budgets=sorted({a['top_c'] for a in hist if a['batch_size']==batch});assert len(budgets)==25
                for budget in budgets:
                    s=scan[:,budget-1]
                    points.append(dict(batch=batch,top_c=budget,candidate_coverage=float((gt_rank<budget).float().mean()),
                                       scanned_mean=float(s.mean()),scanned_p95=float(torch.quantile(s,.95))))
            reference[key]=f'{mode}_{repeat}'
            results.append(dict(mode=mode,repeat=repeat,points=points))
    dump(RUN/'QUALITY.json',dict(status='complete',input=meta,routing='FP32 inner product, stable center ID ties',
         metric='candidate coverage@10 and scan size; no QPS or measured final ANN Recall',results=results))


def sources():
    old=json.loads((ROOT/'V100/index_build_optimization/20261202_assignment_gemm_fusion/SOURCE_LOCK.json').read_text())
    paths=set(old)|{'baseline/assignment_gemm_dispatch/adapter.py','baseline/assignment_gemm_dispatch/run.py'}
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(paths)}


def queue(gpu):
    import fcntl
    from baseline.rabitq_comparison.gpu import NVML
    assert json.loads((RUN/'APPROVAL.json').read_text())['approved']
    assert json.loads((RUN/'SMOKE.json').read_text())['status']=='passed'
    lock=(RUN/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen=sources();dump(RUN/'SOURCE_LOCK.json',frozen)
    for p in frozen:
        out=CACHE/'source'/p;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((ROOT/p).read_bytes())
    nv=NVML();prefix=ROOT/'.conda/envs/TCR';done=[]
    jobs=[(m,0,'audit') for m in MODES[1:4]]+[(m,r,'formal') for r in range(3) for m in (MODES if r!=1 else MODES[::-1])]
    for mode,repeat,kind in jobs+[('quality',0,'quality')]:
        # Evaluate quality only when at least one optimized final partition differs.
        if kind=='quality' and all(json.loads((RUN/f'{m}_{r}.json').read_text())['exact_previous'] for m in MODES[:4] for r in range(3)):
            dump(RUN/'QUALITY.json',dict(status='identical_partitions',note='All final centers/labels match reference; no new QPS claim.'));continue
        name=f'{mode}_{repeat}' if kind=='formal' else f'{mode}_audit' if kind=='audit' else 'quality'
        assert not (RUN/f'{name}.log').exists()
        while not nv.idle(gpu):
            dump(RUN/'PROGRESS.json',dict(status='waiting_for_gpu',job=name,completed=done));time.sleep(10)
        state=nv.state(gpu);assert sources()==frozen
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=state['uuid'],CUDA_HOME=str(prefix),TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1')
        env['PATH']=str(prefix/'bin')+':'+env.get('PATH','')
        if not done:dump(RUN/'ENVIRONMENT.json',dict(device=state,git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
        command=[str(prefix/'bin/python'),'-m','baseline.assignment_gemm_dispatch.run', 'quality'] if kind=='quality' else [str(prefix/'bin/python'),'-m','baseline.assignment_gemm_dispatch.run','worker','--mode',mode,'--repeat',str(repeat),'--kind',kind]
        with (RUN/f'{name}.log').open('x') as log,(RUN/f'{name}.gpu.jsonl').open('x') as mon:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            dump(RUN/'PROGRESS.json',dict(status='running',job=name,pid=child.pid,completed=done,gpu=gpu))
            while child.poll() is None:
                state=nv.state(gpu);state['epoch']=time.time();mon.write(json.dumps(state)+'\n');mon.flush()
                if any(p['pid']!=child.pid for p in state['processes']):
                    child.terminate();child.wait();raise RuntimeError('foreign GPU process')
                time.sleep(.5)
        if child.returncode:
            dump(RUN/'PROGRESS.json',dict(status='failed',job=name,returncode=child.returncode,completed=done));raise RuntimeError(name)
        assert sources()==frozen;done.append(name)
    dump(RUN/'PROGRESS.json',dict(status='complete',completed=done,gpu=gpu))
    dump(RUN/'QUEUE_AUDIT.json',dict(status='passed',source_hashes=True,single_gpu=True,completed=done))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','worker','queue','quality'])
    p.add_argument('--gpu',type=int,default=5);p.add_argument('--mode',choices=MODES,default='hybrid')
    p.add_argument('--repeat',type=int,default=0);p.add_argument('--kind',choices=['audit','formal'],default='formal')
    a=p.parse_args();RUN.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    if a.action=='smoke':smoke()
    elif a.action=='queue':queue(a.gpu)
    elif a.action=='quality':quality()
    else:worker(a.mode,a.repeat,a.kind)
