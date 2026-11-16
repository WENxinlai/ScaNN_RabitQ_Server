"""Instrument existing fixed-index dedup requests without changing package files.

Diagnostic only: saved LAION indexes, tau=.85, Q=10K, NeMo K64 / SemHash M4 ef64.
Nested wall times use exclusive accounting; GPU events are stream intervals.
"""
import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager
import csv
import gzip
import inspect
import json
import os
from pathlib import Path
import textwrap
import time
import types
import traceback
import numpy as np
from baseline.incremental_dedup.common import ROOT, metrics, precision, sha_array, sha_file, write_json

RESULTS=ROOT/'V100/semantic_dedup_incremental'
HIST=RESULTS/'20261112_laion_image_dual_tau_v1'
NEMO=RESULTS/'20261113_laion_nemo_cached_v1'


def read(p):return json.loads(Path(p).read_text())


class Profiler:
    def __init__(self,gpu=False,trace=False):
        self.gpu=gpu;self.trace=trace;self.stack=[];self.stats=defaultdict(lambda:dict(calls=0,inclusive_wall_s=0.,exclusive_wall_s=0.))
        self.events=[];self.counters=defaultdict(int)

    @contextmanager
    def span(self,name,gpu=False):
        record=None;events=None
        if self.trace:
            import torch
            record=torch.profiler.record_function('dedup/'+name);record.__enter__()
        if self.gpu and gpu:
            import torch
            events=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True));events[0].record()
        frame=[time.perf_counter(),0.];self.stack.append(frame)
        try:yield
        finally:
            elapsed=time.perf_counter()-frame[0];self.stack.pop()
            if self.stack:self.stack[-1][1]+=elapsed
            s=self.stats[name];s['calls']+=1;s['inclusive_wall_s']+=elapsed;s['exclusive_wall_s']+=elapsed-frame[1]
            if events:events[1].record();self.events.append((name,*events))
            if record:record.__exit__(None,None,None)

    def result(self):
        for name,a,b in self.events:
            s=self.stats[name];s['cuda_stream_ms']=s.get('cuda_stream_ms',0.)+a.elapsed_time(b)
        return dict(stages=dict(self.stats),counters=dict(self.counters))


def instrument(function,profiler,mapping,extra=None):
    """Wrap selected original AST statements; no numerical statements replaced."""
    source=textwrap.dedent(inspect.getsource(function));tree=ast.parse(source)
    hits=defaultdict(int)
    class Insert(ast.NodeTransformer):
        def visit_Assign(self,node):return self.wrap(node)
        def visit_Return(self,node):return self.wrap(node)
        def visit_Expr(self,node):return self.wrap(node)
        def wrap(self,node):
            self.generic_visit(node)
            code=ast.unparse(node)
            # Python 3.10 and 3.11 unparse tuple assignment targets differently.
            if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0], ast.Tuple):
                code=', '.join(ast.unparse(x) for x in node.targets[0].elts)+' = '+ast.unparse(node.value)
            for prefix,(name,gpu) in mapping.items():
                if code.startswith(prefix):
                    hits[prefix]+=1
                    ctx=ast.Call(ast.Attribute(ast.Name('_prof',ast.Load()),'span',ast.Load()),[ast.Constant(name)], [ast.keyword('gpu',ast.Constant(gpu))])
                    return ast.copy_location(ast.With([ast.withitem(ctx,None)],[node]),node)
            return node
    tree=Insert().visit(tree);ast.fix_missing_locations(tree)
    assert set(hits)==set(mapping),(function.__name__,set(mapping)-set(hits))
    namespace=dict(function.__globals__);namespace['_prof']=profiler;namespace.update(extra or {})
    exec(compile(tree,inspect.getsourcefile(function)+' [diagnostic AST]','exec'),namespace)
    return namespace[function.__name__],dict(hits)


def wrap_method(obj,name,profiler,label,counter=None):
    original=getattr(obj,name)
    def wrapped(*args,**kwargs):
        if counter:counter(args,kwargs)
        with profiler.span(label):return original(*args,**kwargs)
    setattr(obj,name,wrapped)
    return lambda:setattr(obj,name,original)


def restore_semhash(base):
    from usearch.index import Index as UIndex
    from vicinity.backends.usearch import UsearchBackend,UsearchArgs
    from semhash import SemHash
    from semhash.index import Index
    from baseline.dedup_extensions.semhash_adapter import SemHashRunner,PrecomputedEncoder
    from baseline.dedup_extensions.semhash_skip_exact import passthrough_records
    folder=ROOT/'.cache/semantic_dedup_incremental/20261112_laion_image_dual_tau_v1/semhash_m4'
    prep=read(HIST/'semhash_m4/RESULTS.json')['preparation']
    assert sha_file(folder/'index.usearch')==prep['index_sha256']
    idx=UIndex.restore(str(folder/'index.usearch'));assert idx is not None and len(idx)==len(base) and idx.connectivity==4
    idx.expansion_search=64
    runner=SemHashRunner.__new__(SemHashRunner);runner.encoder=PrecomputedEncoder()
    backend=UsearchBackend(idx,UsearchArgs(dim=base.shape[1],connectivity=4,expansion_add=128,expansion_search=64))
    runner.instance=SemHash(Index(base,[[{'text':f'S:{i}'}] for i in range(len(base))],backend),runner.encoder,['text'],True)
    original=SemHash.deduplicate
    namespace=dict(original.__globals__);namespace['remove_exact_duplicates']=passthrough_records
    fn=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
    runner.instance.deduplicate=types.MethodType(fn,runner.instance)
    return runner,dict(index_path=str(folder/'index.usearch'),index_sha256=prep['index_sha256'],dtype=str(idx.dtype),connectivity=idx.connectivity)


def restore_nemo(base):
    import cupy as cp
    from cuml.cluster import KMeans
    from cuml.internals.input_utils import input_to_cuml_array
    from nemo_curator.stages.deduplication.semantic import pairwise
    from baseline.dedup_extensions.nemo_cached_adapter import CachedNeMoRunner
    prep=read(NEMO/'nemo_k64/RESULTS.json')['preparation'];p=Path(prep['partition_cache_path'])
    assert sha_file(p)==prep['partition_cache_sha256']
    saved=np.load(p);r=CachedNeMoRunner.__new__(CachedNeMoRunner)
    r.base=base;r.clusters=64;r.batch_size=1024;r.centers=saved['centers'];r.labels=saved['labels']
    r.partitions=[]
    for k in range(64):
        ids=np.flatnonzero(r.labels==k);r.partitions.append((ids,base[ids].copy()))
    r.router=KMeans(n_clusters=64,output_type='cupy',max_iter=300,random_state=100,n_init=1)
    r.router.cluster_centers_=input_to_cuml_array(cp.asarray(r.centers),order='C').array;r.router.n_features_in_=base.shape[1]
    assert sha_file(pairwise.__file__)==prep['kernel_sha256'];r.kernel=pairwise.pairwise_cosine_similarity_batched
    for lo in range(0,len(base),16384):assert np.array_equal(r.route(base[lo:lo+16384]),r.labels[lo:lo+16384])
    r.fingerprint=r.snapshot()
    return r,dict(partition_path=str(p),partition_sha256=prep['partition_cache_sha256'],all_history_routes_verified=True)


@contextmanager
def patch_semhash(r,p):
    inst=r.instance;old=inst.deduplicate;undo=[]
    mappings={'dict_records = self._validate':('record_validation',False),
        'embeddings = featurize':('query_vector_fetch',False),
        'scores = normalize':('fp32_gather_normalize_dot',False),
        'duplicate_records.append':('duplicate_record_creation',False),
        'result = DeduplicationResult':('result_container',False),
        'return map_deduplication':('result_to_strings',False)}
    fn,hits=instrument(old.__func__,p,mappings,extra={'remove_exact_duplicates':old.__func__.__globals__['remove_exact_duplicates']})
    inst.deduplicate=types.MethodType(fn,inst)
    undo.append(wrap_method(inst,'deduplicate',p,'semhash_api'))
    undo.append(wrap_method(inst.index,'query_threshold',p,'candidate_pipeline'))
    backend=inst.index.backend
    undo.append(wrap_method(backend,'threshold',p,'threshold_filter'))
    undo.append(wrap_method(backend,'query',p,'backend_result_arrays'))
    original_search=backend.index.search
    def search(vectors,k,*args,**kwargs):
        p.counters[f'search_k{k}_calls']+=1;p.counters[f'search_k{k}_queries']+=len(vectors)
        with p.span(f'usearch_k{k}'):return original_search(vectors,k,*args,**kwargs)
    backend.index.search=search
    original_threshold=inst.index.query_threshold
    def counted(vectors,threshold):
        answer=original_threshold(vectors,threshold)
        counts=[len(ids) for ids,_ in answer]
        p.counters['fp32_candidate_total']+=sum(counts)
        p.counters['queries_with_candidates']+=sum(n>0 for n in counts)
        p.counters['max_candidates']=max(counts,default=0)
        return answer
    inst.index.query_threshold=counted
    try:yield hits
    finally:
        inst.index.query_threshold=original_threshold
        backend.index.search=original_search
        for restore in reversed(undo):restore()
        inst.deduplicate=old


@contextmanager
def patch_nemo(r,p):
    old_query=r.query;old_kernel=r.kernel
    qm={'labels = self.route':('routing',True), 'qi = np.flatnonzero':('cpu_assembly',False),
        'ids, vectors = self.partitions':('cpu_assembly',False), 'combined = np.concatenate':('cpu_assembly',False),
        'maxima, indices = self.kernel':('native_pairwise',False),
        'scores[qi] = cp.asnumpy':('scores_D2H_wait',False), 'wi = cp.asnumpy':('indices_D2H_wait',False),
        'valid = ':('cpu_witness_and_flags',False),'witness[qi[valid]] = ':('cpu_witness_and_flags',False),
        'flags = np.asarray':('cpu_witness_and_flags',False)}
    km={'cluster_reps = cluster_reps.to':('vectors_H2D',True),
        'max_similarity = torch.zeros':('output_allocation',True),'max_indices = torch.zeros':('output_allocation',True),
        'pairwise_sim_matrix = torch.mm':('matmul',True),'triu_sim_matrix = torch.triu':('triangular_copy',True),
        'triu_sim_matrix[history_count:':('Q_mask',True),'max_values_and_indices = torch.max':('max_reduction',True),
        'max_similarity[start_idx:end_idx] = ':('write_reduction',True),'max_indices[start_idx:end_idx] = ':('write_reduction',True)}
    q,qhits=instrument(old_query.__func__,p,qm);k,khits=instrument(old_kernel,p,km)
    r.query=types.MethodType(q,r);r.kernel=k
    try:yield dict(query=qhits,kernel=khits)
    finally:r.query=old_query;r.kernel=old_kernel


def query(r,method,q):return r.query(q,64,.85) if method=='semhash' else r.query(q,.85)


def main(method,run):
    os.sched_setaffinity(0,set(range(8)));out=run/method;out.mkdir(parents=True,exist_ok=False)
    state=dict(status='restoring',method=method,dataset='LAION',batch=10000,tau=.85,
        setting={'M':4,'expansion_search':64} if method=='semhash' else {'K':64,'B':1024},trials=[],pid=os.getpid(),
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),cpu_affinity=sorted(os.sched_getaffinity(0)),loadavg=os.getloadavg(),
        note='Diagnostic only; CPU machine activity is shared. Existing formal QPS is unchanged.')
    write_json(out/'RESULTS.json',state)
    try:
        from baseline.incremental_dedup.common import Monitor
        from baseline.dedup_extensions.memory import MemoryMonitor
        data=read(HIST/'DATA.json');base=np.load(data['base_path']);q=np.load(data['query_path'])
        assert sha_array(base)==data['base_sha256'] and sha_array(q)==data['query_sha256']
        assert sha_file(data['reference_path'])==data['reference_sha256'];truth=np.load(data['reference_path'])['truth'][:,0]
        hist=HIST/'semhash_m4' if method=='semhash' else NEMO/'nemo_k64'
        previous=read(hist/'RESULTS.json');config=next(c for c in previous['configs'] if c['batch']==10000 and c['tau']==.85 and c['knob']==64)
        t=next(t for t in config['trials'] if t['rep']==0);flagpath=hist/t['flags_file'];assert sha_file(flagpath)==t['flags_sha256']
        with gzip.open(flagpath,'rt') as f:expected=np.array([int(x['delete']) for x in csv.DictReader(f)],dtype=bool)
        start=time.perf_counter()
        if method=='nemo':precision();r,cache=restore_nemo(base)
        else:r,cache=restore_semhash(base)
        state.update(status='running',restore_s=time.perf_counter()-start,cache=cache,historical_median_s=config['median_s'])
        patch=patch_semhash if method=='semhash' else patch_nemo
        with Monitor(out/'GPU.jsonl'),MemoryMonitor(out/'RSS.jsonl'):
            for _ in range(2):
                flags,_,diag=query(r,method,q);assert np.array_equal(flags,expected)
            if method=='nemo':state['same_partition_fp64']=r.audit(q,flags,diag,.85)
            anchor={key:diag[key].copy() for key in ['scores','witness']};np.savez_compressed(out/'EXPECTED.npz',flags=expected,reference=truth,**anchor)
            for rep in range(5):
                for profiled in ([False,True] if rep%2==0 else [True,False]):
                    p=Profiler(gpu=method=='nemo')
                    if profiled:
                        with patch(r,p) as hits:
                            with p.span('request_remainder'):flags,seconds,diag=query(r,method,q)
                        state['instrumentation_hits']=hits
                        details=p.result()
                    else:flags,seconds,diag=query(r,method,q);details=None
                    assert np.array_equal(flags,expected)
                    for key in anchor:assert np.array_equal(diag[key],anchor[key]),key
                    name=f'{"profile" if profiled else "control"}_{rep}.npz'
                    np.savez_compressed(out/name,flags=flags,scores=diag['scores'],witness=diag['witness'])
                    state['trials'].append(dict(rep=rep,profiled=profiled,seconds=seconds,details=details,**metrics(flags,truth),file=name,sha256=sha_file(out/name)))
                    print(method,rep,profiled,seconds,flush=True);write_json(out/'RESULTS.json',state)
            if method=='nemo':
                import torch
                p=Profiler(gpu=False,trace=True)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as trace:
                    with patch(r,p):flags,_,diag=query(r,method,q)
                assert np.array_equal(flags,expected)
                temporary=ROOT/'.cache/semantic_dedup_incremental'/run.name/'nemo.trace.json'
                trace.export_chrome_trace(str(temporary))
                with temporary.open('rb') as src,gzip.open(out/'TRACE.json.gz','wb') as dst:
                    import shutil
                    shutil.copyfileobj(src,dst)
                temporary.unlink()
                events=[dict(name=e.key,calls=e.count,self_cpu_us=e.self_cpu_time_total,self_device_us=e.self_device_time_total) for e in trace.key_averages()]
                write_json(out/'OPERATOR_TIMES.json',sorted(events,key=lambda e:e['self_device_us'],reverse=True))
                assert r.snapshot()==r.fingerprint
        un=[x['seconds'] for x in state['trials'] if not x['profiled']];pro=[x['seconds'] for x in state['trials'] if x['profiled']]
        state.update(status='complete',control_median_s=float(np.median(un)),instrumented_median_s=float(np.median(pro)),
            instrumented_over_control=float(np.median(pro)/np.median(un)),all_outputs_equal_saved_index_control_and_historical_flags=True)
    except BaseException:state.update(status='failed',traceback=traceback.format_exc());raise
    finally:write_json(out/'RESULTS.json',state)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--method',choices=['semhash','nemo'],required=True);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();main(args.method,args.run.resolve())
