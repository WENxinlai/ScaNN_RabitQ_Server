"""One isolated T2I memory/timing worker; formal runs require protocol approval.

Run each method/repetition in a new process. --smoke is a synthetic lifecycle
check, not a performance measurement. Memory and timing modes never share a
process, so RMM statistics do not enter reported uninstrumented query timings.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'baseline'))
from benchmark_similarity_join import OursBackend, normalize, write_json
from benchmark_index_build import dataset, state
from benchmark_anns_confirmed import recall, measure
from baseline.similarity_join_analysis.memory.accounting import TorchAccounting, RmmAccounting, torch_inventory
from baseline.similarity_join_analysis.stages import query_config


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def assert_exclusive(uuid):
    # Keep CAGRA environment independent of PyTorch/CUDA-extension imports.
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                  '--format=csv,noheader,nounits'],text=True)
    for line in text.splitlines():
        fields=[v.strip() for v in line.split(',')]
        if fields[0]==uuid and int(fields[1])!=os.getpid():
            raise RuntimeError(f'GPU occupied by other process: {line}')


def cagra_params(batch):
    history = json.loads((ROOT/'V100/anns_confirmed/T2I/cagra_repeat.json').read_text())
    valid = [r for r in history['measurements'] if r['batch_size']==batch
             and r['valid'] and r['recall_at_10']>=.95]
    return max(valid, key=lambda r:r['qps'])


class Ours:
    def __init__(self, x, smoke):
        import torch
        from baseline.query_kernels.layout import extension as layout
        from baseline.query_kernels.routing import extension as routing
        torch.set_grad_enabled(False)
        hist = json.loads((ROOT/'V100/index_build_optimization/20260922/T2I.json').read_text())['methods']['cuda_cached_fused']
        self.b = OursBackend(x, SimpleNamespace(seed=100, clusters=32 if smoke else 2000,
            kmeans_iters=3 if smoke else 100, index_backend='cuda_cached',
            quantize_backend='fused', index_options=hist['index_options']))
        self.account = TorchAccounting(torch)
        self.t, self.nc = torch, 32 if smoke else 2000
        layout(); routing()  # Compile outside fresh-build interval.
        self.sync()
        self.version = self.b.version

    def sync(self): self.b.sync()
    def build(self): self.b.build()
    def drop_base(self):
        del self.b.x
        gc.collect(); self.sync()
        return dict(released=True, reason='Independent-query search uses quantized index, not original vectors')
    def set_query(self, q): self.q = self.t.from_numpy(q).cuda()
    def drop_query(self):
        del self.q
        gc.collect(); self.sync()
    def host(self, result): return tuple(v.cpu().numpy() for v in result)
    def search(self, budget):
        b = self.b
        with query_config('scan_v6_q32_alias', 'histogram'):
            return b.integration.full_pipeline_search_from_raw_queries(self.q, b.dim, b.p,
                b.centers, b.codes, b.scales, b.norms, b.ids, b.assignments, budget, 10, self.nc)
    def inventory(self): return torch_inventory(state(self.b))


class Cagra:
    def __init__(self, x, instrument):
        import cupy as cp
        import cuvs
        import rmm
        from cuvs.common import Resources
        from cuvs.neighbors import cagra
        self.cp, self.module = cp, cagra
        self.account = RmmAccounting(cp, rmm, instrument)
        self.res = Resources()  # Must be created AFTER tracked resource installation.
        self.x = cp.asarray(x)
        self.version = dict(cuvs=cuvs.__version__, cupy=cp.__version__, rmm=rmm.__version__)
        self.params = dict(metric='sqeuclidean', graph_degree=32, intermediate_graph_degree=64,
                           build_algo='nn_descent', nn_descent_niter=20)
        self.sync()
    def sync(self):
        self.res.sync(); self.cp.cuda.runtime.deviceSynchronize()
    def build(self): self.index = self.module.build(self.module.IndexParams(**self.params), self.x, resources=self.res)
    def drop_base(self):
        # CAGRA can borrow a device input without copying. Keep its owner alive.
        ptr = self.index.dataset.__cuda_array_interface__['data'][0]
        borrowed = self.x.data.ptr <= ptr < self.x.data.ptr+self.x.nbytes
        if borrowed:
            self._index_input_owner = self.x
        del self.x
        gc.collect(); self.sync()
        return dict(released=not borrowed, retained_as_index_owner=borrowed,
                    reason='Required borrowed original vectors are part of the index' if borrowed else 'Index owns separate dataset')
    def set_query(self, q):
        self.q = self.cp.asarray(q)
        self.sync()  # CuPy upload stream must finish before cuVS Resources consumes it.
    def drop_query(self):
        del self.q
        gc.collect(); self.sync()
    def search(self, budget):
        distances, ids = self.module.search(self.module.SearchParams(algo='auto', min_iterations=0, **budget),
                                           self.index, self.q, 10, resources=self.res)
        return ids, distances
    def host(self, result):
        self.sync()
        return tuple(self.cp.asnumpy(self.cp.asarray(v)) for v in result)
    def inventory(self):
        rows = []
        for name in ['dataset', 'graph']:
            ai = getattr(self.index, name).__cuda_array_interface__
            dtype = np.dtype(ai['typestr'])
            rows.append(dict(name=name, shape=list(ai['shape']), dtype=str(dtype),
                exported_strides=ai.get('strides'), logical_bytes=int(np.prod(ai['shape'])*dtype.itemsize)))
        return dict(views=rows, note='Logical view sizes only. Dataset stride export may use element strides; do not infer padded allocation or copy through this view. RMM includes retained input owner.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['ours', 'cagra'], required=True)
    p.add_argument('--mode', choices=['memory', 'timing'], default='memory')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f: f.write('{"status":"starting"}\n')
    r = dict(status='running', method=a.method, mode=a.mode, smoke=a.smoke, queries=[],
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
            for directory in ['baseline/similarity_join_analysis/memory','baseline/query_kernels','baseline/index_build_kernels']
            for f in (ROOT/directory).rglob('*') if f.suffix in ['.py','.cu','.cpp']},
        limitations=['Allocator-visible peak is not total physical GPU peak.',
                     'Monitor samples are lower bounds on process peak; no direct cross-allocator reserved-byte equivalence.'])
    for name in ['scann_indexing.py','gemini_quantize.py','integration_copy.py',
                 'baseline/benchmark_similarity_join.py','baseline/benchmark_index_build.py']:
        r['source_sha256'][name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    stop = threading.Event(); worker = None
    try:
        if a.smoke:
            rng = np.random.default_rng(100)
            x,q = [normalize(rng.normal(size=(n,200)).astype('float32')) for n in [4096,64]]
            gt = np.argsort(-(q @ x.T), axis=1)[:,:10]
            batches = [17,64]; r['purpose']='synthetic lifecycle/accounting correctness only; no performance conclusions'
        else:
            # Explicit CLI marker is required; caller records actual user approval in PROTOCOL.
            if os.environ.get('ADVANTAGE_MEMORY_APPROVED') != 'T2I_OURS_CAGRA_V1':
                raise RuntimeError('Formal grid pending explicit approval; use --smoke for correctness only')
            from profile_query_pipeline import monitor
            physical = os.environ['CUDA_VISIBLE_DEVICES']
            uuid = subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
            assert_exclusive(uuid); r.update(gpu_uuid=uuid,physical_gpu=physical)
            worker = threading.Thread(target=monitor,args=(stop,a.output.with_suffix('.gpu.jsonl')),daemon=True)
            worker.start()
            x,q,gt,meta,_,_ = dataset('T2I'); r['ground_truth']=meta; batches=[1000,10000]
        b = Ours(x,a.smoke) if a.method=='ours' else Cagra(x,a.mode=='memory')
        r['versions']=b.version
        r['before_build']=b.account.snapshot()
        if a.mode=='memory': b.account.begin()
        start=time.perf_counter(); b.build(); b.sync()
        r['build_seconds_diagnostic' if a.mode=='memory' else 'build_seconds']=time.perf_counter()-start
        if a.mode=='memory': r['fresh_build_memory']=b.account.end()
        r['inventory']=b.inventory()
        r['resident_with_base']=b.account.snapshot()
        if a.method=='ours' and not a.smoke:
            from profile_query_pipeline import fingerprint_tensor
            r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b.b).items()}
            old=json.loads((ROOT/'V100/query_optimization/20261008/T2I.json').read_text())['index_fingerprints']
            assert r['index_fingerprints']==old, 'P0 fingerprint mismatch'
        # Save CPU-only reference outputs before deleting input; no GT/reference GPU tensors.
        expected={}
        for batch in batches:
            budget=(8 if a.smoke else 48) if a.method=='ours' else (
                dict(itopk_size=64,max_iterations=0,search_width=1) if a.smoke else cagra_params(batch)['params'])
            b.set_query(q[:batch]); expected[batch]=b.host(b.search(budget)); b.drop_query()
        r['base_lifecycle']=b.drop_base()
        r['resident_search_ready']=b.account.snapshot()
        for batch in batches:
            budget=(8 if a.smoke else 48) if a.method=='ours' else (
                dict(itopk_size=64,max_iterations=0,search_width=1) if a.smoke else cagra_params(batch)['params'])
            b.set_query(q[:batch]); b.sync()
            row=dict(batch=batch,budget=budget, correctness_calls=[])
            def check(host):
                same=all(np.array_equal(v,w) for v,w in zip(host,expected[batch]))
                if a.method=='ours':
                    assert same, 'Ours IDs/scores changed after releasing original vectors'
                else:
                    # auto CAGRA multi-CTA searches can vary between identical calls.
                    # Validate scores against retained CPU vectors, not bitwise determinism.
                    ids=host[0].astype('int64')
                    assert np.all((ids>=0)&(ids<len(x)))
                    distances=np.sum((q[:batch,None,:]-x[ids])**2,axis=2)
                    np.testing.assert_allclose(host[1],distances,atol=3e-5,rtol=3e-5)
                quality=recall(host[0],gt[:batch],len(x))
                assert quality['valid'], 'Invalid query output'
                row['correctness_calls'].append(dict(**quality,exactly_equal_to_pre_release=same,
                    ids_sha256=digest(host[0]),scores_sha256=digest(host[1])))
            fn=lambda:b.search(budget)
            if a.mode=='memory':
                for _ in range(2):
                    warm=fn();b.sync();del warm
                row['memory_calls']=[]
                for _ in range(3):
                    b.account.begin();got=fn();b.sync()
                    row['memory_calls'].append(b.account.end())
                    host=b.host(got);del got
                    check(host)
            else:
                got,groups=measure(fn,b.sync);host=b.host(got);del got
                row.update(group_seconds=groups,seconds=float(np.mean(groups)),qps=batch/float(np.mean(groups)))
                check(host)
            row.update(recall(host[0],gt[:batch],len(x)),
                       all_calls_match_pre_release=all(v['exactly_equal_to_pre_release'] for v in row['correctness_calls']),
                       ids_sha256=digest(host[0]),scores_sha256=digest(host[1]))
            if not row['valid']: raise RuntimeError('Invalid query output')
            row['meets_recall_target']=all(v['recall_at_10']>=.95 for v in row['correctness_calls'])
            b.drop_query();r['queries'].append(row);write_json(a.output,r)
        if not a.smoke: assert_exclusive(uuid)
        r['status']='passed' if a.smoke else 'completed'
        # A completed but sub-target measurement cannot enter an equal-quality comparison.
        r['eligible_for_equal_quality_comparison']=not a.smoke and all(v['meets_recall_target'] for v in r['queries'])
        write_json(a.output,r)
    except Exception as exc:
        r.update(status='failed',error=repr(exc));write_json(a.output,r);raise
    finally:
        stop.set()
        if worker:worker.join(timeout=10)


if __name__=='__main__': main()
