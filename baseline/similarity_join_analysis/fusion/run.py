"""Confirmed T2I fusion ablation: two batches, top_c48, fixed P0 index."""
import argparse
from functools import partial
import gc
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

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'baseline'))
from profile_query_pipeline import dataset,state,OursBackend,fingerprint_tensor,measure,monitor,write_json
from profile_query_accepted import trace_query
from benchmark_query_tiles import quality
from benchmark_query_round5 import assert_exclusive
from baseline.query_kernels.layout import launch as current_launch
from baseline.similarity_join_analysis.stages import replay,query_config,STAGES
from baseline.similarity_join_analysis.profile import compact_workload,assert_equal
from baseline.similarity_join_analysis.fusion.ops import launch,capacity_per_query,extension


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); a.output=a.output.resolve()
    safety=json.loads((a.output.parent/'CORRECTNESS.json').read_text())
    assert safety['status']=='passed' and safety['count']==24
    for name,digest in safety['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    with a.output.open('x') as f: f.write('{"status":"running"}\n')
    files=[ROOT/'integration_copy.py',ROOT/'scann_indexing.py',ROOT/'gemini_quantize.py',
           ROOT/'baseline/benchmark_index_build.py',ROOT/'baseline/benchmark_similarity_join.py',
           ROOT/'baseline/profile_query_pipeline.py',ROOT/'baseline/profile_query_accepted.py']
    for folder in ['baseline/similarity_join_analysis','baseline/query_kernels','baseline/index_build_kernels']:
        files += [f for f in (ROOT/folder).rglob('*') if f.suffix in ['.py','.cu','.cpp']]
    r=dict(status='running',dataset='T2I',top_c=48,measurements=[],
        authorization='User confirmed T2I 1M fusion ablation, batch1000/10000, top_c48 on 2026-10-23',
        timing=dict(formal='continuous query wall time; same diagnostic replay for both modes',
                    warmups=2,groups=3,repeats=3,reverse_order=True,
                    includes='preprocess/coarse/metadata/routing/all dynamic allocation/scoring/local top10/global top10',
                    excludes='IO/normalization/H2D/D2H/GT/JIT/build/static capacity preparation',
                    note='Do not replace historical split-sum QPS; events/CUPTI/memory are separate diagnostic calls.'),
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    stop=threading.Event(); worker=None
    try:
        physical=os.environ['CUDA_VISIBLE_DEVICES']
        uuid=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert_exclusive(uuid); r.update(physical_gpu=physical,gpu_uuid=uuid)
        worker=threading.Thread(target=monitor,args=(stop,a.output.with_suffix('.gpu.jsonl')),daemon=True); worker.start()
        x,q,gt,meta,_,_=dataset('T2I'); r['ground_truth']=meta
        hp=ROOT/'V100/index_build_optimization/20260922/T2I.json'
        hist=json.loads(hp.read_text())['methods']['cuda_cached_fused']
        b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,
            index_backend='cuda_cached',quantize_backend='fused',index_options=hist['index_options']))
        t,i=b.torch,b.integration;t.set_grad_enabled(False)
        start=time.perf_counter();b.build();b.sync()
        r['index_preparation']=dict(seconds=time.perf_counter()-start,details=b.detail,note='Single preparation, not fresh-build benchmark')
        r['versions']=b.version
        r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b).items()}
        prior=json.loads((ROOT/'V100/query_optimization/20261008/T2I.json').read_text())
        assert r['index_fingerprints']==prior['index_fingerprints'],'P0 index changed'
        r['same_index_as_p0']=True
        qq,gg=t.from_numpy(q[:10000]).cuda(),t.from_numpy(gt[:10000]).cuda()
        r['query_fingerprint']=fingerprint_tensor(qq);r['gt_fingerprint']=fingerprint_tensor(gg)
        b.sync();start=time.perf_counter()
        counts=t.bincount(b.assignments,minlength=2000)
        capacity=capacity_per_query(counts,48);b.sync()
        r['static_capacity_preparation']=dict(seconds=time.perf_counter()-start,per_query_scores=capacity,
            rule='sum of largest 48 cluster sizes; query independent; allocation and ragged prefix recomputed every call')
        del counts
        extension() # outside formal timing
        launchers=dict(fused=partial(current_launch,'scan_v6_q32_alias'),
                       materialized=partial(launch,materialize=True,per_query_capacity=capacity))
        for batch in [1000,10000]:
            assert_exclusive(uuid)
            with query_config('scan_v6_q32_alias','histogram'):
                expected=i.full_pipeline_search_from_raw_queries(qq[:batch],b.dim,b.p,b.centers,
                    b.codes,b.scales,b.norms,b.ids,b.assignments,48,10,2000)
            rows=[]
            for mode in launchers:
                # Check local arrays before merge, in addition to final IDs/scores.
                def checking(*args):
                    got=launchers[mode](*args); ref=current_launch('scan_v6_q32_alias',*args)
                    assert_equal(t,got,ref)
                    return got
                got=replay(b,qq[:batch],48,'scan_v6_q32_alias','histogram',metadata=True,scan_launcher=checking)
                assert_equal(t,got[:2],expected)
                row=dict(batch_size=batch,mode=mode,ids_scores_equal=True,local_top10_equal=True,
                    **quality(t,got[0],gg[:batch]),groups_s=[])
                assert row['invalid_ids']==row['duplicate_ids']==0
                row['workload']=compact_workload(got[2],a.output.parent,f'T2I_b{batch}_{mode}')
                rows.append(row); r['measurements'].append(row)
            assert rows[0]['workload']['raw_workload']['uncompressed_sha256']==rows[1]['workload']['raw_workload']['uncompressed_sha256']
            for order in [rows,list(reversed(rows))]:
                for row in order:
                    fn=lambda:replay(b,qq[:batch],48,'scan_v6_q32_alias','histogram',scan_launcher=launchers[row['mode']])[:2]
                    got,groups=measure(t,fn);assert_equal(t,got,expected)
                    row['groups_s']+=groups
            # A third reverse round only if groups still unstable (>8%). All retained.
            if any(max(v['groups_s'])/min(v['groups_s'])>1.08 for v in rows):
                for row in reversed(rows):
                    fn=lambda:replay(b,qq[:batch],48,'scan_v6_q32_alias','histogram',scan_launcher=launchers[row['mode']])[:2]
                    got,groups=measure(t,fn);assert_equal(t,got,expected);row['groups_s']+=groups
            for row in rows:
                row['seconds']=st.mean(row['groups_s']); row['qps']=batch/row['seconds']
                row['spread']=max(row['groups_s'])/min(row['groups_s'])
                def diagnostic(**kw):
                    return replay(b,qq[:batch],48,'scan_v6_q32_alias','histogram',scan_launcher=launchers[row['mode']],**kw)
                events=[[t.cuda.Event(enable_timing=True) for _ in range(len(STAGES)+1)] for _ in range(9)]
                gc.disable()
                try:
                    for ev in events: diagnostic(events=ev)
                    b.sync()
                finally: gc.enable()
                row['event_stage_ms']=[{s:ev[j].elapsed_time(ev[j+1]) for j,s in enumerate(STAGES)} for ev in events]
                row['trace']=trace_query(t,lambda:diagnostic(annotate=True),a.output.parent/f'T2I_b{batch}_{row["mode"]}.trace.json')
                b.sync();before=t.cuda.memory_allocated(); t.cuda.reset_peak_memory_stats()
                result=diagnostic(); b.sync()
                row['memory']=dict(before_allocated=before,peak_allocated=t.cuda.max_memory_allocated(),
                    extra_peak_allocated=t.cuda.max_memory_allocated()-before,
                    reserved_after=t.cuda.memory_reserved(),
                    candidate_score_payload_bytes=row['workload']['useful_dot_products']*4 if row['mode']=='materialized' else 0,
                    candidate_score_capacity_bytes=batch*capacity*4 if row['mode']=='materialized' else 0,
                    common_local_output_bytes=batch*48*10*8)
                del result
                print('FUSION',batch,row['mode'],row['seconds'],row['qps'],row['recall_at_10'],flush=True)
            assert_exclusive(uuid);write_json(a.output,r)
        r['status']='completed'; write_json(a.output,r)
    except Exception as exc:
        r.update(status='failed',error=repr(exc));write_json(a.output,r);raise
    finally:
        stop.set()
        if worker: worker.join(timeout=10)


if __name__=='__main__': main()
