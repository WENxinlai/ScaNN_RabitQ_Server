"""Confirmed LAION large-batch register-prefetch validation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import threading
import time
from types import SimpleNamespace
from profile_query_pipeline import ROOT, dataset, state, OursBackend, fingerprint_tensor, measure, monitor, write_json
from benchmark_query_tiles import quality
from baseline.query_kernels.optimized import extension as old_extension
from baseline.query_kernels.selection import extension as selection_extension, launch as selection_launch
from baseline.query_kernels.warp import extension as warp_extension, launch as warp_launch
from baseline.query_kernels.layout import extension as layout_extension, launch as layout_launch
from baseline.query_kernels.prefetch import extension, launch as prefetch_launch
from baseline.query_kernels.tiles import extension as tiles_extension, launch as tile_launch
from baseline.query_kernels.context import QueryIndexContext


def assert_exclusive(uuid):
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    others=[line for line in lines.splitlines() if line.split(',')[0].strip()==uuid and int(line.split(',')[1])!=os.getpid()]
    if others: raise RuntimeError('GPU interference; preserve partial results and retry later: '+str(others))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['LAION'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:f.write('{}')
    stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,a.output.with_suffix('.gpu.jsonl')),daemon=True);worker.start()
    r=dict(status='running',dataset=a.dataset,started=datetime.now(timezone.utc).isoformat(),
           authorization='2026-10-11 confirmed LAION 1M batch10000 reference/v6 q32 alias/register-prefetch; 3 diagnostic then all 44 historical budgets',
           ablation=[],cache_ablation=[],full=[],diagnostics=[],selections={},
           timing=dict(warmups=2,groups=3,repeats=3,main='cast/pad/rotation mean + full pipeline mean',includes=['task preparation','scan','final GPU top-k'],excludes=['IO','normalization','H2D','D2H','build','GT','JIT']),
           source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in
               [Path(__file__).resolve(),ROOT/'integration_copy.py',ROOT/'scann_indexing.py',ROOT/'gemini_quantize.py',ROOT/'baseline/benchmark_similarity_join.py',ROOT/'baseline/benchmark_index_build.py',*sorted((ROOT/'baseline/query_kernels').glob('*.py')),*sorted((ROOT/'baseline/query_kernels').glob('*.cu')),*sorted((ROOT/'baseline/query_kernels').glob('*.cpp'))]})
    try:
        physical=os.environ['CUDA_VISIBLE_DEVICES']
        uuid=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert_exclusive(uuid);r['gpu_uuid']=uuid;r['physical_gpu']=physical
        x,q,gt,meta,_,_=dataset(a.dataset);r['ground_truth']=meta
        histpath=ROOT/f'V100/index_build_optimization/20260922/{a.dataset}.json'
        hist=json.loads(histpath.read_text())['methods']['cuda_cached_fused']
        r['history']={'path':str(histpath.relative_to(ROOT)),'sha256':hashlib.sha256(histpath.read_bytes()).hexdigest()}
        b=OursBackend(x,SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend='cuda_cached',quantize_backend='fused',index_options=hist['index_options']))
        t,i=b.torch,b.integration;t.set_grad_enabled(False);old_extension();tiles_extension();selection_extension();warp_extension();layout_extension();extension();b.sync()
        start=time.perf_counter();b.build();b.sync();r['index_preparation']={'seconds':time.perf_counter()-start,'details':b.detail,'note':'Single fixed index, not fresh-build benchmark'}
        r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b).items()}
        prior=json.loads((ROOT/f'V100/query_optimization/20261008/{a.dataset}.json').read_text())
        r['same_index_as_p0']=r['index_fingerprints']==prior['index_fingerprints'];assert r['same_index_as_p0']
        qq,gg=t.from_numpy(q).cuda(),t.from_numpy(gt).cuda()
        b.sync();start=time.perf_counter();ctx=QueryIndexContext(b.assignments,b.ids,2000);b.sync()
        r['static_context_preparation']={'seconds':time.perf_counter()-start,'allocated_bytes':ctx.allocated_bytes,'note':'Additional build/load preparation, not free'}
        preps={}
        for batch in [10000]:preps[batch]=measure(t,lambda:i.rotate_queries(i.prepare_queries_half_padded(qq[:batch],b.dim),b.p))

        def run(batch,c,variant,cached=False,expected=None):
            os.environ['RABITQ_QUERY_BACKEND']=variant;qr,prep=preps[batch]
            (ids,scores),groups=measure(t,lambda:i.full_pipeline_search(qr,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=c,target_k=10,num_clusters=2000,query_context=ctx if cached else None))
            row=dict(batch_size=batch,top_c=c,variant=variant,cached=cached,preprocess_group_s=prep,pipeline_group_s=groups,seconds=st.mean(prep)+st.mean(groups),**quality(t,ids,gg[:batch]))
            row['qps']=batch/row['seconds'];assert row['invalid_ids']==row['duplicate_ids']==0
            if expected is not None:
                row.update(ids_equal=bool(t.equal(ids,expected[0])),scores_equal=bool(t.equal(scores,expected[1])))
                assert row['ids_equal'] and row['scores_equal'],row
            return row,(ids,scores)

        def paired(batch,c,configs):
            assert_exclusive(uuid);out=[];expected=None
            for variant,cached in configs:
                row,result=run(batch,c,variant,cached,expected)
                if expected is None:expected=result
                out.append(row)
            noisy=any(max(v['pipeline_group_s'])/min(v['pipeline_group_s'])>1.08 for v in out)
            regress=any(v['qps']<out[1]['qps'] for v in out[2:])
            if noisy or regress:
                original=[dict(v) for v in out]
                for row in reversed(out):
                    new,_=run(batch,c,row['variant'],row['cached'],expected)
                    row['pipeline_group_s']=row['pipeline_group_s']+new['pipeline_group_s']
                    row['seconds']=st.mean(row['preprocess_group_s'])+st.mean(row['pipeline_group_s']);row['qps']=batch/row['seconds']
                r.setdefault('rechecks',[]).append({'batch_size':batch,'top_c':c,'initial':original,'merged':out,'reason':'noise or regression; keep all groups'})
            for v in out:v['speedup_vs_reference']=v['qps']/out[0]['qps']
            assert_exclusive(uuid)
            return out

        for batch in [10000]:
            budgets=sorted({max([v for v in hist['measurements'] if v['batch_size']==batch and v['recall_at_10']>=target],key=lambda v:v['qps'])['top_c'] for target in [.9,.95,.98]})
            previous='scan_v6_q32_alias'
            cached=False
            variants=['scan_v7_q32_prefetch']
            assert budgets==[79,180,512]
            for c in budgets:
                rows=paired(batch,c,[('reference',False),(previous,cached)]+[(v,cached) for v in variants])
                r['ablation']+=rows;write_json(a.output,r)
                print('ABLATION',a.dataset,batch,c,[(v['variant'],round(v['speedup_vs_reference'],3)) for v in rows],flush=True)
            scores={}
            for v in [previous]+variants:
                ratios=[]
                for c in budgets:
                    rr=[x for x in r['ablation'] if x['batch_size']==batch and x['top_c']==c]
                    ratios.append(next(x['qps'] for x in rr if x['variant']==v)/next(x['qps'] for x in rr if x['variant']==previous))
                scores[v]={'geomean':math.exp(st.mean(math.log(x) for x in ratios)), 'min':min(ratios)}
            eligible=[v for v in scores if scores[v]['min']>=1]
            winner=variants[0]  # One fixed candidate; archive full-grid regressions too.
            r['selections'][batch]={'ablation_vs_previous':scores,'tile_winner':winner,'cached':cached,'previous':previous}
            configs=list(dict.fromkeys([('reference',False),(previous,cached),(winner,cached)]))
            for c in sorted({v['top_c'] for v in hist['measurements'] if v['batch_size']==batch}):
                rows=paired(batch,c,configs);r['full']+=rows;write_json(a.output,r)
                print('FULL',a.dataset,batch,c,'recall',rows[0]['recall_at_10'],'ratios',[(v['variant'],round(v['speedup_vs_reference'],3)) for v in rows],flush=True)
            rows=[v for v in r['full'] if v['batch_size']==batch]
            prev={v['top_c']:v for v in rows if v['variant']==previous}
            winning=[v for v in rows if v['variant']==winner]
            ratios=[v['qps']/prev[v['top_c']]['qps'] for v in winning]
            accepted=winner!=previous and min(ratios)>=1
            r['selections'][batch].update(accepted=accepted,full_vs_previous_min=min(ratios),full_vs_previous_median=st.median(ratios),final_variant=winner if accepted else previous)
            # Separate instrumented scan. Capture unchanged reference task inputs once.
            for c in budgets:
                capture={};original=i.module.launch_fused
                def take(*args):capture['args']=args;return original(*args)
                i.module.launch_fused=take
                try:run(batch,c,'reference')
                finally:i.module.launch_fused=original
                prof_variant={'reference':'scan_q64','scan_split':'scan_q64','scan_split_d128':'scan_q64_d128'}.get(winner,winner)
                args=capture['args'];expected=original(*args)
                prof=(prefetch_launch if prof_variant.startswith('scan_v7_') else layout_launch if prof_variant.startswith('scan_v6_') else warp_launch if prof_variant.startswith('scan_v5_') else selection_launch if prof_variant.startswith('scan_v3_') else tile_launch)(prof_variant,*args,profile=True);b.sync()
                assert all(t.equal(x,y) for x,y in zip(expected,prof[:2]))
                cycles=prof[2].sum(0).cpu().tolist();total=sum(cycles)
                r['diagnostics'].append({'batch_size':batch,'top_c':c,'variant':prof_variant,'block_cycle_sums':dict(zip(['load_and_wait','wmma_and_wait','score_top10_and_wait','output_and_wait'],cycles)),'fractions':[v/total for v in cycles], 'caveat':'Instrumented block-cycle sum including barrier waits, not uninstrumented wall-time attribution; never used as QPS'})
                del args,prof,expected,capture
                write_json(a.output,r)
        r['status']='complete';assert_exclusive(uuid)
    except Exception as exc:r.update(status='failed',error=repr(exc));raise
    finally:
        os.environ.pop('RABITQ_QUERY_BACKEND',None);r['finished']=datetime.now(timezone.utc).isoformat();write_json(a.output,r);stop.set();worker.join(timeout=12)


if __name__=='__main__':main()
