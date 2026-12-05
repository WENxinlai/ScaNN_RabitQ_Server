"""Confirmed A2/A5. Each method runs in a fresh process on one visible GPU."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from .solvers import solve, diagnostics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'V100/partition_opt'
CACHE = ROOT/'.cache/partition_opt'


def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n'); tmp.replace(path)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@torch.no_grad()
def inputs(group, case):
    if group == 'A2':
        # Read-only reuse of proven ID split and normalized cosine data.
        from baseline.stpq.bench_cuda_v2 import load_data
        xn, _, _, cn, ln, manifest = load_data(case)
        manifest = dict(manifest, input_sha256=digest(xn), labels_sha256=digest(ln),
                        initial_centers_sha256=digest(cn), fixed_partition=True,
                        warm_start='saved centers (not necessarily previous anisotropic iterate)')
        return (torch.from_numpy(np.array(xn, copy=True)).cuda(),
                torch.from_numpy(np.array(ln, dtype=np.int64, copy=True)).cuda(),
                torch.from_numpy(np.array(cn, copy=True)).cuda(), manifest)
    d = int(case); n, k = 200000, 2000
    g = torch.Generator(device='cuda'); g.manual_seed(100)
    centers = torch.nn.functional.normalize(torch.randn(k,d,device='cuda',generator=g),dim=1)
    labels = torch.arange(k, device='cuda').repeat_interleave(n//k)
    x = torch.nn.functional.normalize(centers[labels]+.5/np.sqrt(d)*torch.randn(n,d,device='cuda',generator=g), dim=1)
    order = torch.randperm(n, device='cuda', generator=g)
    x, labels = x[order], labels[order]
    return x, labels, centers, dict(seed=100, generation='normalized cluster_direction + Gaussian noise, sigma=.5/sqrt(D)',
           samples_per_cluster=100, row_order='seeded shuffle', input_sha256=digest(x.cpu().numpy()),
           labels_sha256=digest(labels.cpu().numpy()), initial_centers_sha256=digest(centers.cpu().numpy()),
           warm_start='generating unit cluster directions', synthetic=True)


@torch.no_grad()
def run(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = OUT/args.group/str(args.case)/args.method
    out.mkdir(parents=True, exist_ok=True)
    result = dict(group=args.group, case=args.case, method=args.method, status='loading',
                  pid=os.getpid(), gpu_id=os.getenv('CUDA_VISIBLE_DEVICES'), trials=[])
    dump(out/'RESULT.json', result)
    x, labels, previous, manifest = inputs(args.group,args.case)
    result.update(n=len(x), k=len(previous), d=x.shape[1], manifest=manifest,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    # The Cholesky adapter compiles the unchanged assignment extension even
    # though only its Python update is used. Keep compilation out of timing.
    if args.method.startswith('chol'):
        from baseline.index_build_kernels.optimized import load_extension
        load_extension()
    result['status'] = 'warmup'; dump(out/'RESULT.json',result)
    try:
        warm = solve(args.method,x,labels,previous); torch.cuda.synchronize(); del warm
        for trial in range(3):
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
            resident = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            c = solve(args.method,x,labels,previous)
            torch.cuda.synchronize(); elapsed = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated()
            result['trials'].append(dict(trial=trial, update_s=elapsed, active_peak_bytes=peak,
                input_resident_bytes=resident, incremental_peak_bytes=peak-resident,
                reserved_peak_bytes=torch.cuda.max_memory_reserved()))
            result['status'] = 'measuring'; dump(out/'RESULT.json',result)
            print(args.group,args.case,args.method,trial,elapsed,peak/2**20,flush=True)
            if trial < 2: del c
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status='oom', error=str(exc)); dump(out/'RESULT.json',result); return
    assert torch.isfinite(c).all()
    refpath = CACHE/args.group/str(args.case)/'chol_grouped.pt'
    if args.method == 'chol_grouped':
        refpath.parent.mkdir(parents=True,exist_ok=True); torch.save(c.cpu(),refpath)
    reference = torch.load(refpath, weights_only=True, map_location='cuda')
    # Diagnostics allocate FP64 arrays only after recording formal FP32 peaks.
    result['quality'] = diagnostics(x,labels,c,reference=reference)
    result['quality']['empty_cluster_preserved'] = bool(torch.equal(c[torch.bincount(labels,minlength=len(c))==0],previous[torch.bincount(labels,minlength=len(c))==0]))
    result.update(status='complete',mean_update_s=float(np.mean([r['update_s'] for r in result['trials']])),
                  std_update_s=float(np.std([r['update_s'] for r in result['trials']],ddof=1)))
    dump(out/'RESULT.json',result)


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--group',choices=['A2','A5'],required=True)
    p.add_argument('--case',required=True);p.add_argument('--method',required=True)
    args = p.parse_args()
    try: run(args)
    except Exception as e:
        dump(OUT/args.group/str(args.case)/args.method/'FAILURE.json',dict(error=repr(e)))
        raise
