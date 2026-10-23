"""Confirmed T2I sharing ablation: three matched q32 controls, fixed P0/c48."""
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
from baseline.similarity_join_analysis.sharing.ops import launch,extension


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--auto-gpu',action='store_true',help='Select an idle GPU after Python imports, before CUDA initialization')
    p.add_argument('--wait-gpu-seconds',type=int,default=0)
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
        authorization='User confirmed T2I 1M 16/32-query sharing controls, batch1000/10000, top_c48 on 2026-10-23',
        timing=dict(formal='continuous query wall time; same diagnostic replay for all three modes',
                    warmups=2,groups=3,repeats=3,reverse_order=True,
                    includes='preprocess/coarse/metadata/routing/all dynamic allocation/scoring/local top10/global top10',
                    excludes='IO/normalization/H2D/D2H/GT/JIT/build',
                    note='Do not replace historical split-sum QPS; events/CUPTI/memory are separate diagnostic calls.'),
        source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    stop=threading.Event(); worker=None
    try:
        if a.auto_gpu:
            import torch
            assert not torch.cuda.is_initialized(), 'Select GPU before creating a CUDA context'
            deadline=time.monotonic()+a.wait_gpu_seconds
            while True:
                status=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                idle=[line.split(',')[0].strip() for line in status.splitlines()
                      if all(int(v.strip())==0 for v in line.split(',')[1:])]
                if idle:
                    os.environ['CUDA_VISIBLE_DEVICES']=idle[0]
                    break
                r['waiting_for_gpu']=dict(observed_gpu_status=status,remaining_seconds=max(0,deadline-time.monotonic()))
                write_json(a.output,r)
                if time.monotonic()>=deadline:
                    raise RuntimeError('No idle GPU available; no measurements started')
                print('WAIT: all GPUs occupied; no measurements started',flush=True)
                time.sleep(min(10,max(0,deadline-time.monotonic())))
        physical=os.environ['CUDA_VISIBLE_DEVICES']
        uuid=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert_exclusive(uuid); r.update(physical_gpu=physical,gpu_uuid=uuid)
        import torch
        torch.cuda.init()
        assert_exclusive(uuid)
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
        extension() # outside formal timing
        launchers=dict(shared32=partial(current_launch,'scan_v6_q32_alias'),
                       shared32_padded=partial(launch,mode='shared32_padded'),
                       private16=partial(launch,mode='private16'))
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
                work=got[2]
                divisor=16 if mode=='private16' else 32
                logical_bytes=sum(((num+divisor-1)//divisor)*size*b.dim
                    for num,size in zip(work['queries_per_cluster'],work['vectors_per_cluster']))
                work['candidate_code_load_bytes_logical']=logical_bytes
                row['sharing']=dict(queries_per_candidate_tile=divisor,
                    candidate_code_load_bytes_logical=logical_bytes,
                    dynamic_shared_bytes=32*b.dim*2+max((32 if mode!='shared32' else 16)*b.dim*2,32*16*4),
                    note='Logical requested code loads before cache, not measured DRAM bytes; q32/128 threads/WMMA/top10 fixed')
                row['workload']=compact_workload(got[2],a.output.parent,f'T2I_b{batch}_{mode}')
                rows.append(row); r['measurements'].append(row)
            assert len({v['workload']['raw_workload']['uncompressed_sha256'] for v in rows})==1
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
                    common_local_output_bytes=batch*48*10*8)
                del result
                print('SHARING',batch,row['mode'],row['seconds'],row['qps'],row['recall_at_10'],flush=True)
            assert_exclusive(uuid);write_json(a.output,r)
        r['status']='completed'; write_json(a.output,r)
    except Exception as exc:
        r.update(status='failed',error=repr(exc));write_json(a.output,r);raise
    finally:
        stop.set()
        if worker: worker.join(timeout=10)


if __name__=='__main__': main()
