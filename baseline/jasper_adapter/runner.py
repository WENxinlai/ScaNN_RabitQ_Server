"""Jasper official FFI: correctness and confirmed resident-query benchmark."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / '.cache/jasper_20261030/source'
sys.path[:0] = [str(SOURCE / 'python'), str(ROOT / '.cache/jasper_20261030/python_deps'), str(ROOT / 'baseline')]
from hitcher_adapter.common import sha, write, quality

BEAMS = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536]


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def check_output(ids, scores, x, q, gt):
    ids, scores = np.asarray(ids), np.asarray(scores)
    result = quality(ids, gt[:, :10], len(x))
    result['finite_scores'] = bool(np.isfinite(scores).all())
    result['sorted_scores'] = bool((np.diff(scores, axis=1) >= -1e-6).all())
    result['ids_sha256'] = array_sha(ids)
    result['scores_sha256'] = array_sha(scores)
    if result['valid']:
        # Returned distances should refer to FP16-stored vectors, accumulated in FP32.
        checks = np.unique(np.linspace(0, len(q)-1, min(64, len(q)), dtype=int))
        base = x[ids[checks]].astype(np.float16).astype(np.float64)
        queries = q[checks].astype(np.float16).astype(np.float64)
        exact = ((base-queries[:, None, :])**2).sum(2)
        error = float(np.abs(exact-scores[checks]).max())
        result['returned_l2_max_abs_error'] = error
        result['score_check_rows'] = checks.tolist()
        result['valid'] &= error < 2e-5
    result['valid'] &= result['finite_scores'] and result['sorted_scores']
    return result


class Monitor:
    def __init__(self, gpu):
        self.uuid = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        self.stop = threading.Event()
        self.rows = []
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def sample(self):
        raw = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
        ps=[]
        for line in raw.splitlines():
            fields=[v.strip() for v in line.split(',')]
            if fields[0] == self.uuid:
                ps.append(dict(pid=int(fields[1]), memory_mib=int(fields[2]) if fields[2].isdigit() else None))
        row=dict(time=time.time(),processes=ps,foreign=[p for p in ps if p['pid']!=os.getpid()])
        self.rows.append(row)
        return row

    def loop(self):
        while not self.stop.wait(2):
            try: self.sample()
            except Exception as e: self.rows.append(dict(time=time.time(),error=str(e)))

    def start(self):
        assert not self.sample()['foreign'], 'Selected GPU occupied'
        self.thread.start()

    def check(self):
        self.sample()
        assert not any(r.get('foreign') or r.get('error') for r in self.rows), 'GPU competition or monitoring error'

    def finish(self):
        self.stop.set(); self.thread.join(); self.sample()


def build(torch, jasper, xb):
    torch.cuda.synchronize(); start=time.perf_counter()
    half=xb.half(); torch.cuda.synchronize(); converted=time.perf_counter()
    graph=jasper.Graph.build(half,n_neighbors=64,distance='l2',alpha=1.2,workspace_budget='10GB',on_host=False)
    torch.cuda.synchronize(); constructed=time.perf_counter()
    graph.build_rabitq(bits=4,seed=100)
    torch.cuda.synchronize(); end=time.perf_counter()
    return graph,dict(convert_s=converted-start,graph_s=constructed-converted,quantize_s=end-constructed,total_s=end-start)


def query(graph, q, beam):
    return graph.search_rabitq(q.half(),k=10,beam_width=beam)


def correctness(torch, jasper, output, result):
    rng=np.random.default_rng(100)
    result.update(status='running',kind='correctness',rows=[])
    for dim in [128,200,512]:
        x=rng.normal(size=(2048,dim)).astype(np.float32); x/=np.linalg.norm(x,axis=1,keepdims=True)
        q=rng.normal(size=(65,dim)).astype(np.float32); q/=np.linalg.norm(q,axis=1,keepdims=True)
        # Mix exact self-neighbor checks with independent queries.
        q[:5]=x[[1,10,100,1000,2000]]
        gt=np.argsort(-(q.astype(np.float64)@x.astype(np.float64).T),axis=1)[:,:10]
        g,_=build(torch,jasper,torch.from_numpy(x).cuda())
        qt=torch.from_numpy(q).cuda()
        for beam in [16,64,256,1536]:
            previous=None
            for rep in range(2):
                ids,scores=query(g,qt,beam); torch.cuda.synchronize()
                ids,scores=ids.cpu().numpy(),scores.cpu().numpy()
                row=check_output(ids,scores,x,q,gt)
                row.update(dim=dim,beam_width=beam,rep=rep)
                if previous is not None:
                    row['repeat_ids_equal']=bool(np.array_equal(previous[0],ids))
                    row['repeat_scores_equal']=bool(np.array_equal(previous[1],scores))
                    assert row['repeat_ids_equal'] and row['repeat_scores_equal']
                result['rows'].append(row); write(output,result)
                assert row['valid'], row
                if beam==1536: assert row['recall_at_10']>.97, row
                previous=(ids.copy(),scores.copy())
        # Graph persistence must preserve IDs; RaBitQ codes rebuilt with same seed.
        cached=Path('/tmp')/f'lwx_jasper_correctness_{os.getpid()}_{dim}.graph'
        g.save(str(cached)); g.free()
        g=jasper.Graph.load(str(cached),dim=dim,n_neighbors=64)
        g.build_rabitq(bits=4,seed=100)
        ids,scores=query(g,qt,1536); torch.cuda.synchronize()
        assert np.array_equal(ids.cpu().numpy(),previous[0]), 'Save/load changed IDs'
        assert np.array_equal(scores.cpu().numpy(),previous[1]), 'Save/load changed scores'
        cached.unlink(); g.free(); del qt
        gc.collect(); torch.cuda.empty_cache()
    result['status']='complete'; write(output,result)
    return result


def formal(torch,jasper,args,result,monitor):
    from benchmark_index_build import dataset
    from benchmark_anns_confirmed import measure
    x,q,gt,meta,_,source=dataset(args.dataset)
    result.update(dataset=args.dataset,n_base=len(x),dim=x.shape[1],input_metadata=meta,history_source=source,
                  parameters=dict(R=64,L_build=64,alpha=1.2,bits=4,quantization_seed=100,workspace_budget='10GB',beam_widths=BEAMS,limit='2*beam_width'),
                  timing='GPU-resident FP32 query through GPU top10; 2 warmups + 3x3 wall-clock average',builds=[],measurements=[])
    xb=torch.from_numpy(x).cuda(); qq=torch.from_numpy(q).cuda(); torch.cuda.synchronize()
    # Initialize CUDA libraries on small inputs before official fresh builds.
    begin=time.perf_counter(); warm,_=build(torch,jasper,xb[:2048]); query(warm,qq[:4],16); torch.cuda.synchronize();warm.free()
    result['library_warmup_s']=time.perf_counter()-begin
    gc.collect();torch.cuda.empty_cache();monitor.check()
    g=None
    for rep in range(3):
        if g is not None: g.free();gc.collect();torch.cuda.empty_cache()
        g,times=build(torch,jasper,xb);times['rep']=rep;result['builds'].append(times)
        monitor.check();write(args.output,result)
    # Save the graph once; serialization is separate from the measured fresh build.
    args.cache.mkdir(parents=True,exist_ok=True)
    cache=args.cache/f'{args.dataset}.graph'
    if cache.exists(): raise FileExistsError(cache)
    begin=time.perf_counter();g.save(str(cache));torch.cuda.synchronize()
    result['saved_index']=dict(path=str(cache),bytes=cache.stat().st_size,sha256=sha(cache),save_s=time.perf_counter()-begin,
                               note='Graph/FP16 vectors saved; regenerate RaBitQ with seed100 when loading')
    write(args.output,result)
    for batch in [1000,10000]:
        qt=qq[:batch]
        for beam in BEAMS:
            monitor.check()
            (ids,scores),groups=measure(lambda:query(g,qt,beam),torch.cuda.synchronize)
            host_ids,host_scores=ids.cpu().numpy(),scores.cpu().numpy()
            row=check_output(host_ids,host_scores,x,q[:batch],gt[:batch,:10])
            repeat_ids,repeat_scores=query(g,qt,beam);torch.cuda.synchronize()
            row['repeat_ids_equal']=bool(np.array_equal(host_ids,repeat_ids.cpu().numpy()))
            row['repeat_scores_equal']=bool(np.array_equal(host_scores,repeat_scores.cpu().numpy()))
            row['valid'] &= row['repeat_ids_equal'] and row['repeat_scores_equal']
            row.update(batch_size=batch,beam_width=beam,limit=2*beam,groups_seconds=groups,
                       mean_seconds=statistics.mean(groups),qps=batch/statistics.mean(groups))
            out=args.output.parent/f'{args.dataset}_b{batch}_beam{beam}_neighbors.npz'
            np.savez_compressed(out,ids=host_ids,distances=host_scores)
            row['outputs']=dict(path=str(out),sha256=sha(out))
            result['measurements'].append(row);monitor.check();write(args.output,result)
            print(json.dumps(row),flush=True)
            assert row['valid'], row
    g.free();result['status']='complete'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['correctness','formal'],required=True)
    p.add_argument('--dataset',choices=['SIFT','T2I','LAION'])
    p.add_argument('--gpu',default='0')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path('/tmp/lwx_jasper_indexes_20261030'))
    args=p.parse_args();args.output=args.output.resolve()
    if args.output.exists():raise FileExistsError(args.output)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==args.gpu
    import torch
    import jasper
    torch.set_num_threads(8);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.init()
    result=dict(status='running',mode=args.mode,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip(),
                ffi_sha256=sha(SOURCE/'python/jasper/lib/libjasper_ffi.so'),runner_sha256=sha(Path(__file__)),
                torch=torch.__version__,torch_cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),physical_gpu=args.gpu,
                source_patch_sha256=sha(ROOT/'baseline/jasper_adapter/v100_build.patch'))
    monitor=Monitor(args.gpu);monitor.start()
    try:
        if args.mode=='correctness':correctness(torch,jasper,args.output,result)
        else:formal(torch,jasper,args,result,monitor)
        monitor.check()
    except BaseException:
        result['status']='failed';result['error']=traceback.format_exc();raise
    finally:
        monitor.finish();result['gpu_monitor']=monitor.rows;write(args.output,result)


if __name__=='__main__':main()
