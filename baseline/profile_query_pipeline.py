"""Confirmed P0: fixed-index query profiling, without changing production kernels."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
from types import SimpleNamespace

from benchmark_index_build import dataset, state
from benchmark_similarity_join import ROOT, OursBackend, write_json

STAGES = ['preprocess', 'coarse', 'bias_cast', 'static_counts_offsets',
          'task_routing', 'static_id_cast', 'scan_wrapper', 'final_merge']


def fingerprint_tensor(value):
    value = value.detach().cpu().contiguous()
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.numpy().tobytes()).hexdigest())


def split_query(b, q, top_c, events=None, annotate=False, metadata=False):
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
        counts = t.bincount(b.assignments, minlength=2000)
        offsets = t.cat([t.zeros(1, device=q.device, dtype=t.long), counts.cumsum(0)]).int()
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
        ids_i = b.ids.int()
    boundary(6)
    with label(STAGES[6]):
        raw_scores, raw_ids = i.module.launch_fused(
            b.codes, offsets, qr, qids_i, ranks_i, ptrs_i, active_i,
            b.scales, b.norms, bias, sorted_scores, ids_i, top_c, nq, 10)
    boundary(7)
    with label(STAGES[7]):
        scores, args = raw_scores.topk(10, dim=1)
        ids = t.gather(raw_ids, 1, args)
    boundary(8)
    extra = None
    if metadata:
        sizes = counts[top_ids.long()].sum(dim=1).float()
        extra = dict(active_clusters=active_ids.numel(), query_cluster_pairs=nq*top_c,
                     query_tiles_64=int(((task_counts+63)//64).sum()),
                     query_tile_utilization=float(task_counts.sum()/(((task_counts+63)//64).sum()*64)),
                     queries_per_active_cluster_max=int(task_counts.max()),
                     scanned_vectors_per_query_mean=float(sizes.mean()),
                     scanned_vectors_per_query_max=float(sizes.max()),
                     intermediate_score_id_bytes=nq*top_c*10*8,
                     dynamic_shared_bytes=(16*b.dim+64*b.dim)*2+64*16*4)
    return ids, scores, extra


def measure(t, fn):
    for _ in range(2):
        result = fn()
    t.cuda.synchronize()
    groups = []
    gc.disable()
    try:
        for _ in range(3):
            t.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(3):
                result = fn()
            t.cuda.synchronize()
            groups.append((time.perf_counter()-start)/3)
    finally:
        gc.enable()
    return result, groups


def monitor(stop, path):
    with path.open('x') as f:
        while not stop.is_set():
            row = {'utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid()}
            for key, cmd in {
                'gpus': ['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu,clocks.current.sm,clocks.current.memory,temperature.gpu','--format=csv'],
                'processes': ['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv'],
            }.items():
                try:
                    row[key] = subprocess.check_output(cmd, text=True, timeout=5)
                except Exception as exc:
                    row[key] = repr(exc)
            f.write(json.dumps(row)+'\n'); f.flush()
            stop.wait(5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=['LAION','SIFT','T2I'])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump({'status':'starting'}, f)
    stop = threading.Event()
    worker = threading.Thread(target=monitor, args=(stop, a.output.with_suffix('.gpu.jsonl')), daemon=True)
    worker.start()
    r = dict(status='running', dataset=a.dataset, started=datetime.now(timezone.utc).isoformat(),
             cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), stages=STAGES, measurements=[],
             protocol='User confirmed 2026-10-08 P0; historical top_c at .90/.95/.98; no optimization',
             timing=dict(warmups=2, groups=3, repeats=3, query_includes='cast/pad/rotation/coarse/bias/routing/scan/topk',
                         excludes=['index_build','IO','normalization','H2D','D2H','GT','JIT'],
                         event_note='stream elapsed intervals, including CPU starvation; not pure kernel work'),
             source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                            for f in [Path(__file__).resolve(), ROOT/'integration_copy.py', ROOT/'scann_indexing.py',
                                      ROOT/'gemini_quantize.py', ROOT/'baseline/benchmark_similarity_join.py',
                                      ROOT/'baseline/benchmark_index_build.py',
                                      *sorted((ROOT/'baseline/index_build_kernels').glob('*.py')),
                                      ROOT/'baseline/index_build_kernels/ops.cu']})
    try:
        x,q,gt,meta,_,_ = dataset(a.dataset)
        r['ground_truth'] = meta
        history_path = ROOT/f'V100/index_build_optimization/20260922/{a.dataset}.json'
        history = json.loads(history_path.read_text())['methods']['cuda_cached_fused']
        r['history_source'] = str(history_path.relative_to(ROOT))
        r['history_sha256'] = hashlib.sha256(history_path.read_bytes()).hexdigest()
        args = SimpleNamespace(seed=100, clusters=2000, kmeans_iters=100,
                               index_backend='cuda_cached', quantize_backend='fused',
                               index_options=history['index_options'])
        b = OursBackend(x,args)
        t,i = b.torch,b.integration
        t.set_grad_enabled(False)
        b.build(); b.sync()
        r['index_preparation'] = dict(note='one fresh index for profiling, not a three-build benchmark', details=b.detail)
        r['index_fingerprints'] = {k:fingerprint_tensor(v) for k,v in state(b).items()}
        r['versions'] = b.version
        props = t.cuda.get_device_properties(0)
        r['device'] = dict(name=props.name, sm_count=props.multi_processor_count,
                           shared_memory_per_sm=getattr(props,'shared_memory_per_multiprocessor',None))
        qq,gg = t.from_numpy(q).cuda(),t.from_numpy(gt).cuda()
        write_json(a.output,r)
        for batch in [1000,10000]:
            selected = {}
            for target in [.90,.95,.98]:
                eligible = [v for v in history['measurements'] if v['batch_size']==batch and v['recall_at_10']>=target and v.get('valid',True)]
                best = max(eligible, key=lambda v:v['qps'])
                selected.setdefault(best['top_c'],[]).append(dict(target=target, historical=best))
            def original(topc):
                return i.full_pipeline_search_from_raw_queries(
                    qq[:batch],b.dim,b.p,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,
                    top_c=topc,target_k=10,num_clusters=2000)
            # Original uninstrumented split-sum benchmark used by publication curves.
            folder = a.output.parent / f'{a.dataset}_manual_b{batch}'
            manual = i.benchmark_qps_recall_cuda_manual(
                qq[:batch],b.dim,b.p,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,gg[:batch],
                target_k=10,num_clusters=2000,bench_topc=sorted(selected),M=3,N=3,output_dir=str(folder))
            if manual is None:
                manual = json.loads((folder/'Ours.json').read_text())
            for topc,selection in selected.items():
                row = dict(batch_size=batch,top_c=topc,selection=selection)
                (ref_ids,ref_scores), wall = measure(t, lambda:original(topc))
                row['continuous_wall_group_s'] = wall
                row['continuous_qps'] = batch/statistics.mean(wall)
                pos = manual['topc'].index(topc)
                row['manual'] = {key:manual[key][pos] for key in ['qps','recall@10','avg_time_e2e_s','query_preprocess_group_times_s','search_pipeline_group_times_s','output_validation']}
                ids,scores,extra = split_query(b,qq[:batch],topc,metadata=True)
                row['correctness'] = dict(ids_equal=bool(t.equal(ids,ref_ids)),scores_equal=bool(t.equal(scores,ref_scores)),
                                          max_score_abs_error=float((scores-ref_scores).abs().max()))
                assert row['correctness']['ids_equal'] and row['correctness']['scores_equal'], row['correctness']
                row['workload'] = extra
                _, split_wall = measure(t, lambda:split_query(b,qq[:batch],topc))
                row['split_uninstrumented_wall_group_s'] = split_wall
                row['event_stage_ms'] = []
                events = [[t.cuda.Event(enable_timing=True) for _ in range(len(STAGES)+1)] for _ in range(9)]
                # Initialize lazily-created CUDA events outside measured work.
                for evs in events:
                    for ev in evs: ev.record()
                t.cuda.synchronize()
                gc.disable()
                try:
                    for evs in events:
                        split_query(b,qq[:batch],topc,events=evs)
                    t.cuda.synchronize()
                finally:
                    gc.enable()
                for evs in events:
                    row['event_stage_ms'].append({name:evs[n].elapsed_time(evs[n+1]) for n,name in enumerate(STAGES)})
                # Trace only one call after warm-up; this timing never enters QPS.
                try:
                    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) as prof:
                        split_query(b,qq[:batch],topc,annotate=True)
                        t.cuda.synchronize()
                    row['profiler_operators'] = [dict(name=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total,
                        self_device_us=e.self_device_time_total,device_us=e.device_time_total)
                        for e in prof.key_averages()]
                    trace = a.output.parent/f'{a.dataset}_b{batch}_c{topc}.trace.json'
                    prof.export_chrome_trace(str(trace))
                    td = json.loads(trace.read_text())
                    kernels = {}
                    for e in td['traceEvents']:
                        if e.get('cat') == 'kernel' and 'dur' in e:
                            k = kernels.setdefault(e['name'],{'count':0,'total_us':0.0,'launches':[]})
                            k['count'] += 1; k['total_us'] += e['dur']
                            k['launches'].append({f:e.get('args',{}).get(f) for f in
                                ['grid','block','registers per thread','shared memory','est. achieved occupancy %']})
                    row['profiler_kernels'] = kernels
                    assert kernels, 'No CUPTI kernel events available'
                    with gzip.open(str(trace)+'.gz','wb') as f: f.write(trace.read_bytes())
                    trace.unlink()
                    row['trace_path'] = str(trace.resolve().relative_to(ROOT))+'.gz'
                except Exception as exc:
                    row['profiler_error'] = repr(exc)
                r['measurements'].append(row)
                write_json(a.output,r)
                print('PROFILE',a.dataset,batch,topc,row['correctness'],
                      {s:round(statistics.mean(v[s] for v in row['event_stage_ms']),4) for s in STAGES},flush=True)
        r['status'] = 'complete'
    except Exception as exc:
        r.update(status='failed',error=repr(exc))
        raise
    finally:
        r['finished'] = datetime.now(timezone.utc).isoformat()
        write_json(a.output,r)
        stop.set();worker.join(timeout=12)


if __name__ == '__main__':
    main()
