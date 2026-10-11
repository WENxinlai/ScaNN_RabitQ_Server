"""Approved reprofile of reference and accepted v3/v5; no production edits."""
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

def split_query(b, q, top_c, events=None, annotate=False, metadata=False, variant="reference", context=None, capture=None):
    """Replay exactly the production k=10 operations, exposing stage boundaries.

    scan_wrapper includes C++ output allocation/initialization AND the fused
    kernel. CUDA events measure stream elapsed time (including host gaps).
    CUPTI kernel durations are reported separately, not confused with events.
    """
    t, i = b.torch, b.integration
    def boundary(n):
        if events is not None:
            events[n].record()
    def label(name):
        return t.profiler.record_function('query/' + name) if annotate else nullcontext()
    boundary(0)
    with label(STAGES[0]):
        qh = i.prepare_queries_half_padded(q, b.dim)
        qr = i.rotate_queries(qh, b.p)
    boundary(1)
    with label(STAGES[1]):
        coarse = t.mm(qr, b.centers.T)
        top_scores, top_ids = t.topk(coarse, top_c, dim=1)
    boundary(2)
    with label(STAGES[2]):
        bias = (qr.sum(dim=1, keepdim=True) * (255.0 / 2.0)).half()
        top_ids = top_ids.int()
        top_scores = top_scores.float()
    boundary(3)
    with label(STAGES[3]):
        if context is None:
            counts = t.bincount(b.assignments, minlength=2000)
            offsets = t.cat([t.zeros(1, device=q.device, dtype=t.long), counts.cumsum(0)]).int()
        else:
            context.validate(b.assignments, b.ids, 2000)
            counts, offsets = context.counts, context.offsets
    boundary(4)
    with label(STAGES[4]):
        nq = q.shape[0]
        flat_ids = top_ids.view(-1)
        flat_qids = t.arange(nq, device=q.device).unsqueeze(1).repeat(1, top_c).view(-1)
        flat_scores = top_scores.view(-1)
        flat_ranks = t.arange(top_c, device=q.device).unsqueeze(0).repeat(nq, 1).view(-1)
        sorted_ids, perm = t.sort(flat_ids)
        sorted_qids = flat_qids[perm]
        sorted_ranks = flat_ranks[perm]
        sorted_scores = flat_scores[perm].contiguous()
        active_ids, task_counts = t.unique_consecutive(sorted_ids, return_counts=True)
        ptrs = t.zeros(active_ids.size(0) + 1, device=q.device, dtype=t.int32)
        ptrs[1:] = t.cumsum(task_counts, dim=0)
        qids_i, ranks_i, ptrs_i, active_i = sorted_qids.int(), sorted_ranks.int(), ptrs.int(), active_ids.int()
    boundary(5)
    with label(STAGES[5]):
        ids_i = b.ids.int() if context is None else context.ids_i32
    boundary(6)
    with label(STAGES[6]):
        args = (
            b.codes, offsets, qr, qids_i, ranks_i, ptrs_i, active_i,
            b.scales, b.norms, bias, sorted_scores, ids_i, top_c, nq, 10)
        if capture is not None:
            capture['args'] = args
        raw_scores, raw_ids = i.module.launch_fused(*args) if variant == 'reference' else launch(variant, *args)
    boundary(7)
    with label(STAGES[7]):
        scores, args = raw_scores.topk(10, dim=1)
        ids = t.gather(raw_ids, 1, args)
    boundary(8)
    extra = None
    if metadata:
        sizes = counts[top_ids.long()].sum(dim=1).float()
        qt = 32 if 'q32' in variant else 64
        tc = task_counts.long()
        cs = counts[active_ids.long()].long()
        tiles = (tc+qt-1)//qt
        candidate_tiles = (cs+15)//16
        pairs = int((tc*cs).sum())
        # Only active WMMA warps execute. Padded rows are rounded to 16, not QT.
        padded_pairs = int((((tc+15)//16)*16*candidate_tiles*16).sum())
        query_load_repetitions = candidate_tiles if '_d128' in variant else t.ones_like(cs)
        extra = dict(active_clusters=active_ids.numel(), query_cluster_pairs=nq*top_c,
                     actual_query_tiles=int(tiles.sum()),
                     launched_blocks=int(nq*top_c//qt+active_ids.numel()) if variant!='reference' else active_ids.numel(),
                     query_tile_utilization=float(tc.sum()/(tiles.sum()*qt)),
                     useful_dot_products=pairs, padded_wmma_dot_products=padded_pairs,
                     wmma_useful_fraction=pairs/padded_pairs,
                     scanned_vectors_per_query_mean=float(sizes.mean()),
                     scanned_vectors_per_query_max=float(sizes.max()),
                     candidate_code_load_bytes_algorithmic=int((tiles*cs).sum())*b.dim,
                     query_load_bytes_algorithmic=int((tc*query_load_repetitions).sum())*b.dim*2,
                     intermediate_score_id_bytes=nq*top_c*10*8,
                     note='Logical loads before GPU cache; not measured DRAM bytes. Work counts exclude inactive overlaunched blocks.')

    return ids, scores, extra


def trace_query(t, fn, path):
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) as prof:
        fn(); t.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    td=json.loads(path.read_text()); kernels={}
    for e in td['traceEvents']:
        if e.get('cat')=='kernel' and 'dur' in e:
            k=kernels.setdefault(e['name'],dict(count=0,total_us=0.0,launches=[]))
            k['count']+=1;k['total_us']+=e['dur']
            k['launches'].append({f:e.get('args',{}).get(f) for f in ['grid','block','registers per thread','shared memory']})
    assert kernels, 'CUPTI produced no kernel events'
    with gzip.open(str(path)+'.gz','wb') as f:f.write(path.read_bytes())
    path.unlink()
    return dict(kernels=kernels,path=str(path.relative_to(ROOT))+'.gz')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['LAION','SIFT'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--counter-input-dir',type=Path,required=True)
    a=p.parse_args();a.output=a.output.resolve();a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:f.write('{}')
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,a.output.with_suffix('.gpu.jsonl')),daemon=True);worker.start()
    r=dict(status='running',dataset=a.dataset,started=datetime.now(timezone.utc).isoformat(),measurements=[],stages=STAGES,
           authorization='User confirmed 2026-10-11: accepted vs reference, LAION/SIFT serial, 12 historical diagnostic points',
           timing=dict(warmups=2,groups=3,repeats=3,main='preprocess mean + pipeline mean; separate uninstrumented production call',
                       includes=['preprocess','coarse','task preparation','scan wrapper','final GPU topk'],
                       excludes=['IO','H2D','GT','JIT','build','D2H'],
                       diagnostic='Event intervals include host gaps; CUPTI kernels separate; block cycles include waits. No instrumented timing enters QPS.'),
           source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
             [Path(__file__).resolve(),ROOT/'baseline/profile_query_pipeline.py',ROOT/'baseline/benchmark_query_tiles.py',ROOT/'baseline/benchmark_query_round5.py',ROOT/'integration_copy.py',ROOT/'scann_indexing.py',ROOT/'gemini_quantize.py',ROOT/'baseline/benchmark_similarity_join.py',ROOT/'baseline/benchmark_index_build.py',*sorted((ROOT/'baseline/query_kernels').glob('*.py')),*sorted((ROOT/'baseline/query_kernels').glob('*.cu')),*sorted((ROOT/'baseline/query_kernels').glob('*.cpp')),*sorted((ROOT/'baseline/index_build_kernels').glob('*.py')),*sorted((ROOT/'baseline/index_build_kernels').glob('*.cu'))]})
    try:
        physical=os.environ['CUDA_VISIBLE_DEVICES'];uuid=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert_exclusive(uuid);r.update(physical_gpu=physical,gpu_uuid=uuid)
        x,q,gt,meta,_,_=dataset(a.dataset);r['ground_truth']=meta
        hp=ROOT/f'V100/index_build_optimization/20260922/{a.dataset}.json'
        hist=json.loads(hp.read_text())['methods']['cuda_cached_fused']
        r['history']=dict(path=str(hp.relative_to(ROOT)),sha256=hashlib.sha256(hp.read_bytes()).hexdigest())
        b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend='cuda_cached',quantize_backend='fused',index_options=hist['index_options']))
        t,i=b.torch,b.integration;t.set_grad_enabled(False);selection_extension();warp_extension();b.sync()
        start=time.perf_counter();b.build();b.sync();r['index_preparation']=dict(seconds=time.perf_counter()-start,details=b.detail,note='One fixed index preparation, not formal build benchmark')
        r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b).items()}
        old=json.loads((ROOT/f'V100/query_optimization/20261008/{a.dataset}.json').read_text())
        assert r['index_fingerprints']==old['index_fingerprints'];r['same_index_as_p0']=True
        r['versions']=b.version
        qq,gg=t.from_numpy(q).cuda(),t.from_numpy(gt).cuda()
        b.sync();start=time.perf_counter();ctx=QueryIndexContext(b.assignments,b.ids,2000);b.sync()
        r['static_preparation']=dict(seconds=time.perf_counter()-start,bytes=ctx.allocated_bytes,cost='build/load')
        for batch in [1000,10000]:
            selected={}
            for target in [.9,.95,.98]:
                best=max([v for v in hist['measurements'] if v['batch_size']==batch and v['recall_at_10']>=target],key=lambda v:v['qps'])
                selected.setdefault(best['top_c'],[]).append(target)
            accepted='scan_v5_q64_warp' if a.dataset=='LAION' and batch==10000 else 'scan_v3_q32_d128_both' if a.dataset=='LAION' else 'scan_v3_q64_both'
            cached=not(a.dataset=='LAION' and batch==10000)
            for c,targets in selected.items():
                assert_exclusive(uuid);expected=None;pair=[]
                for variant,context in [('reference',None),(accepted,ctx if cached else None)]:
                    os.environ['RABITQ_QUERY_BACKEND']=variant
                    def prep():return i.rotate_queries(i.prepare_queries_half_padded(qq[:batch],b.dim),b.p)
                    qr,prep_groups=measure(t,prep)
                    def pipeline():return i.full_pipeline_search(qr,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=c,target_k=10,num_clusters=2000,query_context=context)
                    def production():return i.full_pipeline_search_from_raw_queries(qq[:batch],b.dim,b.p,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=c,target_k=10,num_clusters=2000,query_context=context)
                    result,groups=measure(t,pipeline)
                    if expected is None:expected=result
                    assert all(t.equal(x,y) for x,y in zip(result,expected))
                    row=dict(batch_size=batch,top_c=c,targets=targets,variant=variant,cached=context is not None,preprocess_group_s=prep_groups,pipeline_group_s=groups,**quality(t,result[0],gg[:batch]))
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
                        prof=(warp_launch if variant.startswith('scan_v5') else selection_launch)(variant,*args,profile=True);b.sync()
                        assert all(t.equal(x,y) for x,y in zip(raw,prof[:2]))
                        cycles=prof[2].sum(0).cpu().tolist()
                        row['scan_cycles']=dict(sums=cycles,fractions=[v/sum(cycles) for v in cycles],labels=['load_and_wait','wmma_and_wait','score_top10_and_wait','output_and_wait'],warning='Instrumented sums, not wall-time attribution')
                        if .95 in targets:
                            a.counter_input_dir.mkdir(parents=True,exist_ok=True)
                            snap=a.counter_input_dir/f'{a.dataset}_b{batch}.pt'
                            assert not snap.exists()
                            t.save(dict(variant=variant,args=[v.cpu() if t.is_tensor(v) else v for v in args],batch=batch,top_c=c,index_fingerprints=r['index_fingerprints']),snap)
                            row['counter_input']=dict(path=str(snap),sha256=hashlib.sha256(snap.read_bytes()).hexdigest(),note='Local-only diagnostic inputs; never commit')
                        del capture,args,raw,prof
                    pair.append(row);r['measurements'].append(row);write_json(a.output,r)
                    print('PROFILE',a.dataset,batch,c,variant,round(row['qps']),row['correctness'],flush=True)
                # Preserve additional reverse-order timing when groups are noisy.
                if any(max(v['pipeline_group_s'])/min(v['pipeline_group_s'])>1.08 for v in pair):
                    for row in reversed(pair):
                        os.environ['RABITQ_QUERY_BACKEND']=row['variant'];context=ctx if row['cached'] else None
                        qr,pp=measure(t,prep);rr,pg=measure(t,pipeline)
                        assert all(t.equal(x,y) for x,y in zip(rr,expected))
                        row['recheck']=dict(preprocess_group_s=pp,pipeline_group_s=pg,reason='group spread >8%; all original groups retained')
                        row['preprocess_group_s']+=pp;row['pipeline_group_s']+=pg
                        row['seconds']=st.mean(row['preprocess_group_s'])+st.mean(row['pipeline_group_s']);row['qps']=batch/row['seconds']
                assert_exclusive(uuid);write_json(a.output,r)
        r['status']='complete'
    except Exception as e:r.update(status='failed',error=repr(e));raise
    finally:
        os.environ.pop('RABITQ_QUERY_BACKEND',None);r['finished']=datetime.now(timezone.utc).isoformat();write_json(a.output,r);stop.set();worker.join(timeout=12)

if __name__=='__main__':main()
