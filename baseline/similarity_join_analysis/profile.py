"""2026-10-23 confirmed T2I/SIFT fixed-index stage and batch analysis.

Run via -m from /home/lwx. No full search-budget sweep or production changes.
"""
import argparse
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'baseline'))
from profile_query_pipeline import dataset, state, OursBackend, fingerprint_tensor, measure, monitor, write_json
from profile_query_accepted import trace_query
from benchmark_query_tiles import quality
from benchmark_query_round5 import assert_exclusive
from baseline.query_kernels.context import QueryIndexContext
from baseline.similarity_join_analysis.stages import STAGES, replay, query_config

CONFIGS = {
    'T2I': [(1000,48,'scan_v6_q32_alias',False), (10000,48,'scan_v6_q32_alias',False)],
    'SIFT': [(1000,40,'scan_v9_q32_t64',True), (10000,32,'scan_v8_q64_prefetch',True)],
}


def assert_equal(t, a, b):
    assert all(t.equal(x,y) for x,y in zip(a,b)), 'Diagnostic or routing changed IDs/scores'


def compact_workload(work, folder, stem):
    """Retain raw workload counts/top-c IDs without bloating the report JSON."""
    raw = {k:work.pop(k) for k in ['scanned_vectors_per_query','queries_per_cluster','vectors_per_cluster','top_cluster_ids']}
    blob=json.dumps(raw,separators=(',',':')).encode()
    path=folder/(stem+'.workload.json.gz')
    with gzip.open(path,'xb') as f:
        f.write(blob)
    work['raw_workload']=dict(path=str(path.relative_to(ROOT)),uncompressed_sha256=hashlib.sha256(blob).hexdigest())
    return work


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=list(CONFIGS),required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output=a.output.resolve();a.output.parent.mkdir(parents=True,exist_ok=True)
    safety=json.loads((a.output.parent/'CORRECTNESS.json').read_text())
    assert safety['status']=='passed' and safety['count']==24
    for name,digest in safety['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    with a.output.open('x') as f:
        f.write('{"status":"running"}\n')
    sources=[ROOT/'integration_copy.py',ROOT/'scann_indexing.py',ROOT/'gemini_quantize.py',
        ROOT/'baseline/benchmark_similarity_join.py',ROOT/'baseline/benchmark_index_build.py',
        ROOT/'baseline/profile_query_pipeline.py',ROOT/'baseline/profile_query_accepted.py',
        ROOT/'baseline/benchmark_query_tiles.py',ROOT/'baseline/benchmark_query_round5.py',
        *sorted((ROOT/'baseline/similarity_join_analysis').glob('*.py')),
        *sorted((ROOT/'baseline/query_kernels').glob('*.py')),*sorted((ROOT/'baseline/query_kernels').glob('*.cu')),
        *sorted((ROOT/'baseline/query_kernels').glob('*.cpp')),
        *sorted((ROOT/'baseline/index_build_kernels').glob('*.py')),*sorted((ROOT/'baseline/index_build_kernels').glob('*.cu')),
        *sorted((ROOT/'baseline/index_build_kernels').glob('*.cpp'))]
    r=dict(status='running',dataset=a.dataset,started=datetime.now(timezone.utc).isoformat(),stages=STAGES,
        authorization='User explicitly confirmed 2026-10-23 T2I/SIFT stage grid and fixed-10K batch control',
        measurements=[],batch_control=[],
        timing=dict(warmups=2,groups=3,repeats=3,formal='mean preprocess + mean pipeline',
                    continuous='Separate uninstrumented raw-query call',
                    includes=['preprocess','coarse','dynamic workspace','routing','scan wrapper','GPU topk'],
                    excludes=['IO','normalization','H2D','D2H','GT','JIT','build'],
                    diagnostic='Independent events and CUPTI. Event intervals include host gaps. Replay groups independent ID cast before routing.'),
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
    stop=threading.Event();worker=None
    try:
        physical=os.environ['CUDA_VISIBLE_DEVICES']
        uuid=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert_exclusive(uuid);r.update(physical_gpu=physical,gpu_uuid=uuid)
        worker=threading.Thread(target=monitor,args=(stop,a.output.with_suffix('.gpu.jsonl')),daemon=True);worker.start()
        x,q,gt,meta,_,_=dataset(a.dataset);r['ground_truth']=meta
        hp=ROOT/f'V100/index_build_optimization/20260922/{a.dataset}.json'
        hist=json.loads(hp.read_text())['methods']['cuda_cached_fused']
        r['build_source']=dict(path=str(hp.relative_to(ROOT)),sha256=hashlib.sha256(hp.read_bytes()).hexdigest())
        b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend='cuda_cached',quantize_backend='fused',index_options=hist['index_options']))
        t,i=b.torch,b.integration;t.set_grad_enabled(False)
        start=time.perf_counter();b.build();b.sync()
        r['index_preparation']=dict(seconds=time.perf_counter()-start,details=b.detail,note='One index preparation, not a repeated build experiment')
        r['versions']=b.version
        r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b).items()}
        prior=json.loads((ROOT/f'V100/query_optimization/20261008/{a.dataset}.json').read_text())
        assert r['index_fingerprints']==prior['index_fingerprints'],'P0 index changed'
        r['same_index_as_p0']=True
        qq,gg=t.from_numpy(q[:10000]).cuda(),t.from_numpy(gt[:10000]).cuda()
        r['query_fingerprint']=fingerprint_tensor(qq);r['gt_fingerprint']=fingerprint_tensor(gg)
        b.sync();start=time.perf_counter();ctx=QueryIndexContext(b.assignments,b.ids,2000);b.sync()
        r['context_preparation']=dict(seconds=time.perf_counter()-start,bytes=ctx.allocated_bytes,used=a.dataset=='SIFT')

        def production(qv,c,context):
            return i.full_pipeline_search_from_raw_queries(qv,b.dim,b.p,b.centers,b.codes,b.scales,b.norms,
                b.ids,b.assignments,c,10,2000,context)

        def timed(batch,c,backend,routing,context):
            with query_config(backend,routing):
                qr,prep=measure(t,lambda:i.rotate_queries(i.prepare_queries_half_padded(qq[:batch],b.dim),b.p))
                result,groups=measure(t,lambda:i.full_pipeline_search(qr,b.centers,b.codes,b.scales,b.norms,
                    b.ids,b.assignments,c,10,2000,context))
                continuous_result,wall=measure(t,lambda:production(qq[:batch],c,context))
                assert_equal(t,result,continuous_result)
            return result,dict(preprocess_group_s=prep,pipeline_group_s=groups,continuous_wall_group_s=wall)

        for batch,c,backend,cached in CONFIGS[a.dataset]:
            assert_exclusive(uuid);context=ctx if cached else None;pair=[]
            with query_config('reference','reference'):
                expected=production(qq[:batch],c,None)
            for routing in ['reference','histogram']:
                result,times=timed(batch,c,backend,routing,context);assert_equal(t,result,expected)
                row=dict(batch_size=batch,top_c=c,backend=backend,routing=routing,context=cached,
                    **times,**quality(t,result[0],gg[:batch]))
                assert row['invalid_ids']==row['duplicate_ids']==0
                row.update(ids_equal=True,scores_equal=True)
                def split(**kw):return replay(b,qq[:batch],c,backend,routing,context,**kw)
                si,ss,work=split(metadata=True);assert_equal(t,(si,ss),expected)
                row['workload']=compact_workload(work,a.output.parent,f'{a.dataset}_b{batch}_c{c}_{routing}')
                _,row['split_wall_group_s']=measure(t,split)
                events=[[t.cuda.Event(enable_timing=True) for _ in range(len(STAGES)+1)] for _ in range(9)]
                for evs in events:
                    for ev in evs:ev.record()
                b.sync();gc.disable()
                try:
                    for evs in events:split(events=evs)
                    b.sync()
                finally:gc.enable()
                row['event_stage_ms']=[{s:ev[n].elapsed_time(ev[n+1]) for n,s in enumerate(STAGES)} for ev in events]
                row['trace']=trace_query(t,lambda:split(annotate=True),a.output.parent/f'{a.dataset}_b{batch}_{routing}.trace.json')
                pair.append(row);r['measurements'].append(row)
                write_json(a.output,r)
            if any(max(v['pipeline_group_s'])/min(v['pipeline_group_s'])>1.08 or
                   max(v['continuous_wall_group_s'])/min(v['continuous_wall_group_s'])>1.08 for v in pair) or st.mean(pair[1]['pipeline_group_s'])>st.mean(pair[0]['pipeline_group_s']):
                for row in reversed(pair):
                    result,times=timed(batch,c,backend,row['routing'],context);assert_equal(t,result,expected)
                    row['reverse_recheck']=times
                    for key,values in times.items():row[key]+=values
            for row in pair:
                row['seconds']=st.mean(row['preprocess_group_s'])+st.mean(row['pipeline_group_s'])
                row['qps']=batch/row['seconds']
                row['continuous_seconds']=st.mean(row['continuous_wall_group_s'])
                row['continuous_qps']=batch/row['continuous_seconds']
                print('STAGE',a.dataset,batch,c,row['routing'],round(row['qps']),flush=True)
            assert_exclusive(uuid);write_json(a.output,r)

        # Fixed queries, index, backend, top_c and context; only batch partition changes.
        _,c,backend,cached=CONFIGS[a.dataset][0];context=ctx if cached else None
        with query_config(backend,'histogram'):
            full=production(qq,c,context)
            full_coarse=t.topk(t.mm(i.rotate_queries(i.prepare_queries_half_padded(qq,b.dim),b.p),b.centers.T),c,dim=1).indices
            chunks=[]
            for start in range(0,10000,1000):
                qv=qq[start:start+1000];got=production(qv,c,context)
                assert_equal(t,got,tuple(v[start:start+1000] for v in full));chunks.append(got)
                ci=t.topk(t.mm(i.rotate_queries(i.prepare_queries_half_padded(qv,b.dim),b.p),b.centers.T),c,dim=1).indices
                assert t.equal(ci,full_coarse[start:start+1000]),'Batch partition changed candidates'
            del chunks,full_coarse
            for micro in [1000,10000]:
                def workload():
                    # Common destination is outside timing; its writes are included.
                    for start in range(0,10000,micro):
                        ids,scores=production(qq[start:start+micro],c,context)
                        out_ids[start:start+micro].copy_(ids)
                        out_scores[start:start+micro].copy_(scores)
                    return out_ids,out_scores
                out_ids,out_scores=t.empty_like(full[0]),t.empty_like(full[1])
                result,groups=measure(t,workload);assert_equal(t,result,full)
                row=dict(total_queries=10000,microbatch=micro,top_c=c,backend=backend,
                    context=cached,routing='histogram',wall_group_s=groups,
                    ids_scores_candidates_equal=True,**quality(t,result[0],gg))
                r['batch_control'].append(row)
            # Always reverse replay both partition schedules; retain all timing groups.
            for row in reversed(r['batch_control']):
                micro=row['microbatch']
                result,groups=measure(t,workload);assert_equal(t,result,full)
                row['reverse_group_s']=groups;row['wall_group_s']+=groups
                row['seconds']=st.mean(row['wall_group_s']);row['qps']=10000/row['seconds']
                row['note']='Continuous 10K-query workload; equal output buffers preallocated for both schedules; output copies included. Not the historical split-sum QPS.'
        assert_exclusive(uuid)
        for name,digest in r['source_sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,'Source changed during run: '+name
        r['status']='complete'
    except Exception as exc:
        r.update(status='failed',error=repr(exc));raise
    finally:
        r['finished']=datetime.now(timezone.utc).isoformat();write_json(a.output,r)
        stop.set()
        if worker:worker.join(timeout=12)


if __name__=='__main__':
    main()
