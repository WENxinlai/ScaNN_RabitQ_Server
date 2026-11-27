"""Fixed-label centroid aggregation: isolate CPU-style grouping on a GPU."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
METHODS = ['sample_atomic', 'local1024', 'global_segment']


def digest(x):
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


def extension():
    return load(name='centroid_aggregation_v1', sources=[str(HERE/'ops.cu')],
                extra_cuda_cflags=['-O3'], extra_cflags=['-O3'], verbose=False)


def run(ops, x, labels, k, method, profile=False):
    """All sorting, boundary discovery, allocation, sums and normalization timed."""
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if profile else None
    if events: events[0].record()
    sums = torch.zeros((k,x.shape[1]),dtype=torch.float64,device=x.device)
    counts = torch.zeros(k,dtype=torch.int64,device=x.device)
    if method == 'local1024':
        # Partial last data block is sorted separately, avoiding sentinel labels.
        n = len(labels); full = n//1024*1024
        parts = []
        if full:
            v,i = torch.sort(labels[:full].view(-1,1024),dim=1,stable=True)
            parts.append((v.flatten(),i.flatten()))
        if full<n:
            v,i = torch.sort(labels[full:],stable=True); parts.append((v,i))
        keys = torch.cat([p[0] for p in parts]); ids = torch.cat([p[1] for p in parts])
        head = torch.empty(n,dtype=torch.bool,device=x.device)
        head[0] = True; head[1:] = keys[1:] != keys[:-1]; head[::1024] = True
        starts = torch.cat((torch.nonzero(head).flatten(), labels.new_tensor([n])))
    elif method == 'global_segment':
        keys,ids = torch.sort(labels,stable=True)
        counts = torch.bincount(keys,minlength=k)
        offsets = torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    if events: events[1].record()
    if method == 'sample_atomic': ops.atomic(x,labels,sums,counts)
    elif method == 'local1024': ops.local(x,keys,ids,starts,sums,counts,1024)
    elif method == 'global_segment': ops.global_sum(x,ids,offsets,sums,counts)
    else: raise ValueError(method)
    if events: events[2].record()
    means = ops.means(sums,counts)
    if events:
        events[3].record(); torch.cuda.synchronize()
        detail = dict(zip(['prepare_ms','aggregate_and_merge_ms','normalize_ms'],
                  [events[j].elapsed_time(events[j+1]) for j in range(3)]))
    else: detail = {}
    return (sums,counts,means), detail


def cpu_reference(x, labels, k):
    sums=torch.zeros(k,x.shape[1],dtype=torch.float64)
    # Chunk input conversion to bound reference-only CPU memory use.
    for lo in range(0,len(x),16384):
        sums.index_add_(0,labels[lo:lo+16384],x[lo:lo+16384].double())
    counts=torch.bincount(labels,minlength=k)
    means=sums/counts.clamp_min(1)[:,None]
    return sums,counts,means


def validate(got, ref):
    got = [a.cpu() for a in got]
    assert torch.equal(got[1],ref[1])
    torch.testing.assert_close(got[0],ref[0],atol=1e-9,rtol=1e-11)
    torch.testing.assert_close(got[2],ref[2],atol=1e-11,rtol=1e-11)
    return dict(counts_equal=True,max_sum_abs=float((got[0]-ref[0]).abs().max()),
                max_mean_abs=float((got[2]-ref[2]).abs().max()),
                relative_sum_l2=float(torch.linalg.norm(got[0]-ref[0])/torch.linalg.norm(ref[0]).clamp_min(1e-300)))


def correctness(ops):
    rows=[]; gen=torch.Generator().manual_seed(100)
    # Empty clusters, very uneven membership, tile boundaries, dimensions not multiple of 32/128.
    for n,d,k,pattern in [(1,7,3,'one'),(1031,37,11,'random'),(4097,128,19,'one'),(2055,512,17,'random')]:
        x=torch.randn(n,d,generator=gen)
        labels=torch.zeros(n,dtype=torch.long) if pattern=='one' else torch.randint(k-2,(n,),generator=gen)
        ref=cpu_reference(x,labels,k); xx=x.cuda(); yy=labels.cuda()
        for name in METHODS:
            # Also validate current-stream correctness.
            stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream): out,_=run(ops,xx,yy,k,name)
            stream.synchronize()
            rows.append(dict(n=n,d=d,k=k,pattern=pattern,method=name,**validate(out,ref)))
    return rows


def check_exclusive():
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    uuid=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    others=[s for s in apps.splitlines() if s.split(',')[0].strip()==uuid and int(s.split(',')[1])!=os.getpid()]
    if others: raise RuntimeError('Other compute processes on selected GPU: '+repr(others))
    return subprocess.check_output(['nvidia-smi','-i',gpu,
        '--query-gpu=uuid,memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu',
        '--format=csv,noheader'],text=True).strip()


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--check-only',action='store_true'); args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f: f.write('{}')
    result=dict(status='running',authorization='2026-11-27 user approved fixed-label center aggregation ablation',
                device=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,
                source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in [Path(__file__),HERE/'ops.cu']})
    def save(): args.output.write_text(json.dumps(result,indent=2)+'\n')
    try:
        torch.set_num_threads(8); ops=extension()
        result['correctness']=correctness(ops); save(); print('CORRECTNESS PASSED',flush=True)
        if args.check_only:
            result['status']='complete'; return
        path=ROOT/'.cache/anns_confirmed/LAION/run_20260914_final/base.npy'
        cache=ROOT/'.cache/semantic_dedup_incremental/20261022_formal_v1/LAION/ours_index.pt'
        provenance=json.loads((ROOT/'V100/semantic_dedup_incremental/20261022_formal_v1/LAION/data/DATA.json').read_text())
        xcpu=torch.from_numpy(np.load(path)); state=torch.load(cache,map_location='cpu',weights_only=True)
        labels_cpu=state['assignments'].clone(); ids=state['ids']
        assert torch.equal(ids.sort().values,torch.arange(len(ids)))
        assert torch.all(labels_cpu[ids][1:]>=labels_cpu[ids][:-1])
        assert xcpu.shape==(1000000,512) and labels_cpu.shape==(1000000,)
        assert int(labels_cpu.min())>=0 and int(labels_cpu.max())<2000
        assert digest(xcpu)==provenance['base_sha256']
        result['input']=dict(base=str(path),index=str(cache),data_sha256=digest(xcpu),
            labels_sha256=digest(labels_cpu),shape=list(xcpu.shape),k=2000,
            label_order='original row order; assignments[ids] is sorted',
            dtype='FP32 input / FP64 sums and means / int64 counts')
        del state,ids
        ref=cpu_reference(xcpu,labels_cpu,2000)
        cc=ref[1]; num_tiles=(len(labels_cpu)+1023)//1024
        local_sizes=[]
        for tile in labels_cpu.split(1024): local_sizes.extend(torch.unique(tile,return_counts=True)[1].tolist())
        result['structure']=dict(clusters_nonempty=int((cc>0).sum()),cluster_min=int(cc.min()),
            cluster_median=float(cc.double().median()),cluster_max=int(cc.max()),data_tiles=num_tiles,
            local_runs=len(local_sizes),local_run_mean=float(np.mean(local_sizes)),
            local_run_median=float(np.median(local_sizes)),local_run_p95=float(np.percentile(local_sizes,95)),
            logical_atomic_sum_counts=dict(sample_atomic=len(labels_cpu)*512,local1024=len(local_sizes)*512,global_segment=0))
        x=xcpu.cuda(); labels=labels_cpu.cuda(); torch.cuda.synchronize()
        result['samples']=[]; result['diagnostics']=[]; result['gpu_checks']=[]
        # Warm both GPU work and allocator paths, then alternate method order.
        for name in METHODS:
            for _ in range(2): out,_=run(ops,x,labels,2000,name)
            torch.cuda.synchronize(); validate(out,ref); del out
        for rep in range(5):
            order=METHODS if rep%2==0 else METHODS[::-1]
            for name in order:
                result['gpu_checks'].append(check_exclusive())
                torch.cuda.synchronize(); start=time.perf_counter()
                out,_=run(ops,x,labels,2000,name)
                torch.cuda.synchronize(); seconds=time.perf_counter()-start
                row=dict(method=name,rep=rep,seconds=seconds,**validate(out,ref)); del out
                result['samples'].append(row); save(); print(row,flush=True)
        # Memory peaks and CUDA event decomposition are separate from formal times.
        for name in METHODS:
            gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
            before=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            out,_=run(ops,x,labels,2000,name); torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated(); reserved=torch.cuda.max_memory_reserved()
            output_bytes=sum(t.numel()*t.element_size() for t in out); del out
            profiles=[]
            for _ in range(5):
                out,detail=run(ops,x,labels,2000,name,True); profiles.append(detail); del out
            result['diagnostics'].append(dict(method=name,input_allocated_bytes=before,
                 peak_allocated_bytes=peak,incremental_peak_bytes=peak-before,
                 peak_reserved_bytes=reserved,output_bytes=output_bytes,
                 phase_samples=profiles))
            save()
        result['summary']={name:dict(median_s=statistics.median(r['seconds'] for r in result['samples'] if r['method']==name),
                  min_s=min(r['seconds'] for r in result['samples'] if r['method']==name),
                  max_s=max(r['seconds'] for r in result['samples'] if r['method']==name)) for name in METHODS}
        result['gpu_checks'].append(check_exclusive()); result['status']='complete'
    except BaseException as e:
        result.update(status='failed',error=repr(e)); raise
    finally: save()


if __name__=='__main__': main()
