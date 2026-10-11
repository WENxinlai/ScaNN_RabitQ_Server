"""Approved LAION reprofile of accepted v3/v6 and small-batch regression points."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import threading
import time
from types import SimpleNamespace
from profile_query_pipeline import ROOT, STAGES, dataset, state, OursBackend, fingerprint_tensor, measure, monitor, write_json
from benchmark_query_tiles import quality
from benchmark_query_round5 import assert_exclusive
from baseline.query_kernels.optimized import launch
from baseline.query_kernels.selection import extension as selection_extension, launch as selection_launch
from baseline.query_kernels.warp import extension as warp_extension, launch as warp_launch
from baseline.query_kernels.context import QueryIndexContext

from profile_query_accepted import split_query, trace_query
from baseline.query_kernels.layout import extension as layout_extension, launch as layout_launch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['LAION'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--counter-input-dir',type=Path,required=True)
    a=p.parse_args();a.output=a.output.resolve();a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:f.write('{}')
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,a.output.with_suffix('.gpu.jsonl')),daemon=True);worker.start()
    r=dict(status='running',dataset=a.dataset,started=datetime.now(timezone.utc).isoformat(),measurements=[],stages=STAGES,
           authorization='User confirmed 2026-10-11: LAION accepted v3/v6 vs reference; 19 rows including low-budget regression diagnostics',
           timing=dict(warmups=2,groups=3,repeats=3,main='preprocess mean + pipeline mean; separate uninstrumented production call',
                       includes=['preprocess','coarse','task preparation','scan wrapper','final GPU topk'],
                       excludes=['IO','H2D','GT','JIT','build','D2H'],
                       diagnostic='Event intervals include host gaps; CUPTI kernels separate; block cycles include waits. No instrumented timing enters QPS.'),
           source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
             [Path(__file__).resolve(),ROOT/'baseline/profile_query_pipeline.py',ROOT/'baseline/profile_query_accepted.py',ROOT/'baseline/benchmark_query_tiles.py',ROOT/'baseline/benchmark_query_round5.py',ROOT/'integration_copy.py',ROOT/'scann_indexing.py',ROOT/'gemini_quantize.py',ROOT/'baseline/benchmark_similarity_join.py',ROOT/'baseline/benchmark_index_build.py',*sorted((ROOT/'baseline/query_kernels').glob('*.py')),*sorted((ROOT/'baseline/query_kernels').glob('*.cu')),*sorted((ROOT/'baseline/query_kernels').glob('*.cpp')),*sorted((ROOT/'baseline/index_build_kernels').glob('*.py')),*sorted((ROOT/'baseline/index_build_kernels').glob('*.cu'))]})
    try:
        physical=os.environ['CUDA_VISIBLE_DEVICES'];uuid=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert_exclusive(uuid);r.update(physical_gpu=physical,gpu_uuid=uuid)
        x,q,gt,meta,_,_=dataset(a.dataset);r['ground_truth']=meta
        hp=ROOT/f'V100/index_build_optimization/20260922/{a.dataset}.json'
        hist=json.loads(hp.read_text())['methods']['cuda_cached_fused']
        r['history']=dict(path=str(hp.relative_to(ROOT)),sha256=hashlib.sha256(hp.read_bytes()).hexdigest())
        b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend='cuda_cached',quantize_backend='fused',index_options=hist['index_options']))
        t,i=b.torch,b.integration;t.set_grad_enabled(False);selection_extension();layout_extension();b.sync()
        start=time.perf_counter();b.build();b.sync();r['index_preparation']=dict(seconds=time.perf_counter()-start,details=b.detail,note='One fixed index preparation, not formal build benchmark')
        r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b).items()}
        old=json.loads((ROOT/f'V100/query_optimization/20261008/{a.dataset}.json').read_text())
        assert r['index_fingerprints']==old['index_fingerprints'];r['same_index_as_p0']=True
        r['versions']=b.version
        qq,gg=t.from_numpy(q).cuda(),t.from_numpy(gt).cuda()
        b.sync();start=time.perf_counter();ctx=QueryIndexContext(b.assignments,b.ids,2000);b.sync()
        r['static_preparation']=dict(seconds=time.perf_counter()-start,bytes=ctx.allocated_bytes,cost='build/load')
        for batch in [1000,10000]:
            selected = {77:[.90],176:[.95],512:[.98],43:[],64:[]} if batch==1000 else {79:[.90],180:[.95],512:[.98]}
            accepted='scan_v3_q32_d128_both' if batch==1000 else 'scan_v6_q32_alias'
            cached=batch==1000
            for c,targets in selected.items():
                assert_exclusive(uuid);expected=None;pair=[]
                configs=[('reference',None),(accepted,ctx if cached else None)]
                if batch==1000 and c in (43,64,176): configs.append(('scan_v6_q32_alias',ctx))
                for variant,context in configs:
                    os.environ['RABITQ_QUERY_BACKEND']=variant
                    def prep():return i.rotate_queries(i.prepare_queries_half_padded(qq[:batch],b.dim),b.p)
                    qr,prep_groups=measure(t,prep)
                    def pipeline():return i.full_pipeline_search(qr,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=c,target_k=10,num_clusters=2000,query_context=context)
                    def production():return i.full_pipeline_search_from_raw_queries(qq[:batch],b.dim,b.p,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=c,target_k=10,num_clusters=2000,query_context=context)
                    result,groups=measure(t,pipeline)
                    if expected is None:expected=result
                    assert all(t.equal(x,y) for x,y in zip(result,expected))
                    row=dict(accepted=variant==accepted,batch_size=batch,top_c=c,targets=targets,variant=variant,cached=context is not None,preprocess_group_s=prep_groups,pipeline_group_s=groups,**quality(t,result[0],gg[:batch]))
                    row['seconds']=st.mean(prep_groups)+st.mean(groups);row['qps']=batch/row['seconds']
                    assert row['invalid_ids']==row['duplicate_ids']==0
                    _,row['continuous_wall_group_s']=measure(t,production)
                    def split(**kw):return split_query(b,qq[:batch],c,variant=variant,context=context,**kw)
                    si,ss,work=split(metadata=True)
                    row['correctness']=dict(ids_equal=bool(t.equal(si,expected[0])),scores_equal=bool(t.equal(ss,expected[1])),max_score_abs_error=float((ss-expected[1]).abs().max()))
                    assert row['correctness']['ids_equal'] and row['correctness']['scores_equal']
                    row['workload']=work
                    _,row['split_uninstrumented_wall_group_s']=measure(t,split)
                    events=[[t.cuda.Event(enable_timing=True) for _ in range(len(STAGES)+1)] for _ in range(9)]
                    for evs in events:
                        for ev in evs:ev.record()
                    b.sync();gc.disable()
                    try:
                        for evs in events:split(events=evs)
                        b.sync()
                    finally:gc.enable()
                    row['event_stage_ms']=[{s:ev[n].elapsed_time(ev[n+1]) for n,s in enumerate(STAGES)} for ev in events]
                    row['trace']=trace_query(t,lambda:split(annotate=True),a.output.parent/f'{a.dataset}_b{batch}_c{c}_{variant}.trace.json')
                    if variant!='reference':
                        capture={};split(capture=capture);args=capture['args']
                        raw=i.module.launch_fused(*args)
                        prof=(layout_launch if variant.startswith('scan_v6') else selection_launch)(variant,*args,profile=True);b.sync()
                        assert all(t.equal(x,y) for x,y in zip(raw,prof[:2]))
                        cycles=prof[2].sum(0).cpu().tolist()
                        row['scan_cycles']=dict(sums=cycles,fractions=[v/sum(cycles) for v in cycles],labels=['load_and_wait','wmma_and_wait','score_top10_and_wait','output_and_wait'],warning='Instrumented sums, not wall-time attribution')
                        if (batch==10000 and c==180) or (batch==1000 and c==176 and variant==accepted) or (batch==1000 and c==43):
                            a.counter_input_dir.mkdir(parents=True,exist_ok=True)
                            snap=a.counter_input_dir/f'{a.dataset}_b{batch}_c{c}_{variant}.pt'
                            assert not snap.exists()
                            t.save(dict(variant=variant,args=[v.cpu() if t.is_tensor(v) else v for v in args],batch=batch,top_c=c,index_fingerprints=r['index_fingerprints']),snap)
                            row['counter_input']=dict(path=str(snap),sha256=hashlib.sha256(snap.read_bytes()).hexdigest(),note='Local-only diagnostic inputs; never commit')
                        del capture,args,raw,prof
                    pair.append(row);r['measurements'].append(row);write_json(a.output,r)
                    print('PROFILE',a.dataset,batch,c,variant,round(row['qps']),row['correctness'],flush=True)
                # Preserve additional reverse-order timing when groups are noisy.
                if any(max(v['pipeline_group_s'])/min(v['pipeline_group_s'])>1.08 for v in pair) or any(v['variant']!='reference' and not v['accepted'] and v['qps']<next(p['qps'] for p in pair if p['accepted']) for v in pair):
                    for row in reversed(pair):
                        os.environ['RABITQ_QUERY_BACKEND']=row['variant'];context=ctx if row['cached'] else None
                        qr,pp=measure(t,prep);rr,pg=measure(t,pipeline)
                        assert all(t.equal(x,y) for x,y in zip(rr,expected))
                        row['recheck']=dict(preprocess_group_s=pp,pipeline_group_s=pg,reason='group spread >8% or candidate regression; all groups retained')
                        row['preprocess_group_s']+=pp;row['pipeline_group_s']+=pg
                        row['seconds']=st.mean(row['preprocess_group_s'])+st.mean(row['pipeline_group_s']);row['qps']=batch/row['seconds']
                assert_exclusive(uuid);write_json(a.output,r)
        r['status']='complete'
    except Exception as e:r.update(status='failed',error=repr(e));raise
    finally:
        os.environ.pop('RABITQ_QUERY_BACKEND',None);r['finished']=datetime.now(timezone.utc).isoformat();write_json(a.output,r);stop.set();worker.join(timeout=12)

if __name__=='__main__':main()
