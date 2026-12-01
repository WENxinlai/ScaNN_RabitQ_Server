"""Approved solve-batch/workspace T2I experiment; independent processes."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

ROOT = Path('/home/lwx')
RUN = ROOT/'V100/index_build_optimization/20261201_center_solve_workspace'
CACHE = ROOT/'.cache/center_update_profile/20261201_solve_workspace'
MODES = ('baseline', 'b64', 'b256', 'ball', 'b64_reuse', 'b256_reuse', 'ball_reuse')


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n'); tmp.replace(path)


def sources():
    previous = json.loads((ROOT/'V100/index_build_optimization/20261201_center_update_profile/SOURCE_LOCK.json').read_text())
    paths = set(previous) | {str(p.relative_to(ROOT)) for p in (ROOT/'baseline/center_update_profile').glob('*') if p.suffix in ('.py', '.cu')}
    return {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(paths)}


def worker(mode, repeat, diagnostic):
    import numpy as np
    import torch
    from baseline.partition_ablation import controlled
    from baseline.partition_ablation.common import load_data, sha
    from baseline.center_update_profile.run import setup, new_builder
    from baseline.center_update_profile.solve_workspace import SolveWorkspaceBuilder, load_ops
    from baseline.index_build_kernels.cached import CachedBuilder
    setup(); load_ops()

    def factory(x, method, k, threshold=.1):
        assert method == 'anisotropic' and threshold == .1
        builder = new_builder(x, CachedBuilder if mode == 'baseline' else SolveWorkspaceBuilder)
        if mode != 'baseline':
            builder.linear_batch = {'b64':64, 'b256':256, 'ball':2000}[mode.split('_')[0]]
            builder.reuse_workspace = mode.endswith('_reuse')
            builder.workspace_ops = load_ops() if builder.reuse_workspace else None
        return builder

    x, q, gt, ids, metadata = load_data(); del q, gt
    gx = torch.from_numpy(x).cuda(); initial = gx[torch.from_numpy(ids).cuda()]; del x
    with patch.object(controlled, 'make_builder', factory):
        controlled.fit(gx[:521], gx[:8], 'anisotropic', max_iters=2)
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        out = RUN/(f'{mode}_diagnostic.json' if diagnostic else f'{mode}_{repeat}.json')
        assert not out.exists(), out
        if not diagnostic:
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            centers, labels, order, counts, info = controlled.fit(gx, initial, 'anisotropic')
            torch.cuda.synchronize(); elapsed = time.perf_counter()-begin
            result = dict(partition_s=elapsed, active_peak=torch.cuda.max_memory_allocated(),
                          reserved_peak=torch.cuda.max_memory_reserved(), implementation=info,
                          shifts_sha256=sha(np.asarray(info['shifts'],dtype=np.float64)))
        else:
            builder = factory(gx, 'anisotropic', 2000); centers = initial.clone(); samples=[]
            shifts=[]
            for iteration in range(100):
                labels, _ = builder.assign(centers); old = centers.clone()
                torch.cuda.synchronize()
                selected = iteration in (20,49,99)
                prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) if selected else None
                if prof: prof.__enter__()
                builder.update(labels, centers); torch.cuda.synchronize()
                if prof:
                    prof.__exit__(None,None,None)
                    trace = CACHE/f'{mode}_iter{iteration+1}.json'; trace.parent.mkdir(parents=True,exist_ok=True)
                    prof.export_chrome_trace(str(trace))
                    events = json.loads(trace.read_text())['traceEvents']
                    kernels = [e for e in events if e.get('cat')=='kernel']; assert kernels
                    names={}
                    for e in kernels:
                        item=names.setdefault(e['name'],dict(count=0,ms=0.))
                        item['count']+=1; item['ms']+=e['dur']/1000
                    samples.append(dict(iteration=iteration+1,trace=str(trace),
                        kernels=len(kernels),kernel_ms=sum(e['dur'] for e in kernels)/1000,
                        names=names,**builder.last_update))
                shifts.append(float((centers-old).norm()))
                if shifts[-1]<1e-5: break
            labels, _ = builder.assign(centers); order=torch.argsort(labels)
            counts=torch.bincount(labels,minlength=2000); torch.cuda.synchronize()
            result=dict(samples=samples,shifts_sha256=sha(np.asarray(shifts,dtype=np.float64)),
                        implementation=dict(iterations=len(shifts),fallbacks=builder.fallbacks))
        assert len(labels)==1000000 and int(counts.sum())==len(labels)
        assert bool(torch.isfinite(centers).all()) and int(labels.min())>=0 and int(labels.max())<2000
        result.update(status='complete',mode=mode,repeat=repeat,diagnostic=diagnostic,input=metadata,
            centers_sha256=sha(centers.cpu().numpy()),labels_sha256=sha(labels.cpu().numpy()),
            order_sha256=sha(order.cpu().numpy()),counts_sha256=sha(counts.cpu().numpy()),torch=torch.__version__)
        ref=RUN/'baseline_0.json'
        if ref.exists():
            reference=json.loads(ref.read_text())
            keys=['centers_sha256','labels_sha256','order_sha256','counts_sha256','shifts_sha256']
            result['exact_reference']=all(result[k]==reference[k] for k in keys)
            if not result['exact_reference']:
                result['status']='correctness_failed'; dump(out,result)
                raise AssertionError('Output or iteration trajectory differs from baseline')
        else:
            assert mode=='baseline' and repeat==0 and not diagnostic
            result['exact_reference']=True
        dump(out,result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('input','samples','implementation')},indent=2))


def queue(gpu):
    import fcntl
    from baseline.rabitq_comparison.gpu import NVML
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'queue.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen=sources(); lockpath=RUN/'SOURCE_LOCK.json'
    if lockpath.exists(): assert json.loads(lockpath.read_text())==frozen,'Source changed; archive before restart'
    else: dump(lockpath,frozen)
    for p in frozen:
        dest=CACHE/'source'/p; dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((ROOT/p).read_bytes())
    check=json.loads((RUN/'CORRECTNESS.json').read_text())
    assert check['status']=='complete'
    nv=NVML(); state=nv.state(gpu); prefix=ROOT/'.conda/envs/TCR'
    dump(RUN/'ENVIRONMENT.json',dict(device=state,python=str(prefix/'bin/python'),
         git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=state['uuid'],CUDA_HOME=str(prefix),
        TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    env['PATH']=str(prefix/'bin')+':'+env.get('PATH','')
    jobs=[(m,r,False) for r in range(3) for m in (MODES if r!=1 else tuple(reversed(MODES)))]
    jobs += [(m,0,True) for m in MODES]
    done=[]
    for mode,repeat,diagnostic in jobs:
        name=f'{mode}_diagnostic' if diagnostic else f'{mode}_{repeat}'
        if (RUN/f'{name}.json').exists():
            assert json.loads((RUN/f'{name}.json').read_text())['status']=='complete'
            done.append(name);continue
        while not nv.idle(gpu):
            dump(RUN/'PROGRESS.json',dict(status='waiting_for_gpu',job=name,completed=done));time.sleep(10)
        assert sources()==frozen
        cmd=[str(prefix/'bin/python'),'-m','baseline.center_update_profile.solve_ablation','worker','--mode',mode,'--repeat',str(repeat)]
        if diagnostic:cmd.append('--diagnostic')
        with (RUN/f'{name}.log').open('x') as log,(RUN/f'{name}.gpu.jsonl').open('x') as monitor:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            dump(RUN/'PROGRESS.json',dict(status='running',job=name,pid=child.pid,completed=done,gpu=gpu))
            contaminated=False
            while child.poll() is None:
                state=nv.state(gpu);state['epoch']=time.time();monitor.write(json.dumps(state)+'\n');monitor.flush()
                if any(p['pid']!=child.pid for p in state['processes']):
                    contaminated=True;child.terminate();child.wait();break
                time.sleep(.5)
        if child.returncode or contaminated:
            dump(RUN/'PROGRESS.json',dict(status='failed',job=name,completed=done,returncode=child.returncode,foreign_gpu_activity=contaminated))
            raise RuntimeError(name+' failed; see logs')
        assert sources()==frozen
        done.append(name)
    dump(RUN/'PROGRESS.json',dict(status='complete',completed=done,gpu=gpu))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['worker','queue'])
    parser.add_argument('--gpu',type=int,default=5);parser.add_argument('--mode',choices=MODES,default='baseline')
    parser.add_argument('--repeat',type=int,default=0);parser.add_argument('--diagnostic',action='store_true')
    args=parser.parse_args()
    if args.action=='queue':queue(args.gpu)
    else:worker(args.mode,args.repeat,args.diagnostic)
