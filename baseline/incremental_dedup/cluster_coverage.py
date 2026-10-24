"""Diagnostic only: exact Q-to-S coverage of official NeMo S+Q partitions.

No official pairwise replacement is benchmarked. The custom exact comparisons
measure candidate-set coverage and the potential contribution of earlier Q rows.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np
from baseline.incremental_dedup.common import (
    ROOT, BAND, Monitor, precision, sha_array, sha_file, source_manifest, write_json)

DATA_RUNS = dict(LAION='20261024_cross_set_ours_v1', T2I='20261024_cross_set_ours_v1',
                 SIFT='20261024_sift_full10k_v1')
CLUSTERS = [500, 1000, 2000, 4000, 8000]
TAUS = dict(LAION=.35, T2I=.55, SIFT=.95)


def table(path, rows):
    with Path(path).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)


def read_labels(folder, base_count, query_ids, clusters):
    import pyarrow.parquet as pq
    labels = np.full(base_count+len(query_ids), -1, dtype='i4')
    seen = np.zeros(len(labels), dtype=bool)
    files = []
    for path in sorted(folder.rglob('*.parquet')):
        cluster = int(next(p.split('=')[1] for p in path.parts if p.startswith('centroid=')))
        assert 0 <= cluster < clusters
        frame = pq.ParquetFile(path).read(columns=['id','source'])
        ids = frame['id'].to_numpy(); source = frame['source'].to_numpy()
        historical = ids < base_count
        assert np.array_equal(source, (~historical).astype(source.dtype))
        positions = ids.copy()
        qi = np.searchsorted(query_ids, ids[~historical]-base_count)
        assert np.all(qi < len(query_ids))
        assert np.array_equal(query_ids[qi]+base_count, ids[~historical])
        positions[~historical] = base_count+qi
        assert np.all(positions >= 0) and len(np.unique(positions)) == len(positions)
        assert not seen[positions].any()
        labels[positions] = cluster; seen[positions] = True
        files.append(dict(path=str(path), rows=len(ids), sha256=sha_file(path)))
    assert seen.all(), f'Missing {int((~seen).sum())} rows'
    return labels[:base_count], labels[base_count:], files


def exact_coverage(base, query, base_labels, query_labels, tau):
    """Exhaust all S members of each Q cluster; resolve near-threshold in FP64."""
    import torch
    precision()
    bx = torch.from_numpy(np.array(base, copy=True)).cuda()
    qx = torch.from_numpy(query).cuda()
    n = len(query)
    scores = np.full(n, -np.inf); witness = np.full(n, -1, dtype='i8')
    qq_scores = np.full(n, -np.inf); qq_witness = np.full(n, -1, dtype='i8')
    counts = np.zeros(n, dtype='i8'); checked = np.zeros(n, dtype=bool)
    qq_checked = np.zeros(n, dtype=bool)
    order = np.argsort(base_labels, kind='stable')
    sizes = np.bincount(base_labels, minlength=max(base_labels.max(),query_labels.max())+1)
    ends = np.r_[0,np.cumsum(sizes)]
    for c in np.unique(query_labels):
        qids = np.flatnonzero(query_labels == c)
        sids = order[ends[c]:ends[c+1]]
        counts[qids] = len(sids)
        if len(sids):
            sx = bx[torch.as_tensor(sids, device='cuda')]
            for lo in range(0,len(qids),128):
                ids = qids[lo:lo+128]
                best = torch.full((len(ids),), -torch.inf, device='cuda')
                arg = torch.zeros(len(ids), dtype=torch.long, device='cuda')
                for start in range(0,len(sids),65536):
                    val, idx = (qx[ids] @ sx[start:start+65536].T).max(1)
                    arg = torch.where(val>best,idx+start,arg); best = torch.maximum(best,val)
                scores[ids] = best.cpu().numpy(); witness[ids] = sids[arg.cpu().numpy()]
                near = ids[np.abs(scores[ids]-tau) <= BAND]
                for qi in near:
                    best64, arg64 = -np.inf, -1
                    for start in range(0,len(sids),65536):
                        val, idx = (qx[qi].double() @ sx[start:start+65536].double().T).max(0)
                        if val.item() > best64:
                            best64, arg64 = val.item(), int(idx.item())+start
                    scores[qi] = best64; witness[qi] = sids[arg64]; checked[qi] = True
            del sx
        # Q IDs are ascending, so preceding positions equal earlier source/id rank.
        for lo in range(0,len(qids),128):
            ids = qids[lo:lo+128]
            matrix = qx[ids] @ qx[qids].T
            earlier = torch.as_tensor(qids[None,:] < ids[:,None], device='cuda')
            matrix.masked_fill_(~earlier, -torch.inf)
            val, idx = matrix.max(1)
            qq_scores[ids] = val.cpu().numpy()
            qq_witness[ids] = np.where(np.isfinite(qq_scores[ids]),qids[idx.cpu().numpy()],-1)
            for qi in ids[np.abs(qq_scores[ids]-tau) <= BAND]:
                eligible = qids[qids<qi]
                val, idx = (qx[qi].double() @ qx[eligible].double().T).max(0)
                qq_scores[qi] = val.item(); qq_witness[qi] = eligible[idx.item()]; qq_checked[qi] = True
    del bx,qx
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    return dict(scores=scores,witness=witness,qq_scores=qq_scores,qq_witness=qq_witness,
                counts=counts,fp64_checked=checked,qq_fp64_checked=qq_checked)


def rules(out):
    import torch
    from nemo_curator.stages.deduplication.semantic.pairwise import pairwise_cosine_similarity_batched
    base = np.array([[1,0,0],[.96,.28,0],[0,1,0]],dtype='f4')
    query = np.array([[1,0,0],[0,0,1],[0,0,1],[0,1,0]],dtype='f4')
    sl = np.array([1,0,1]); ql = np.array([0,0,0,2]); tau=.95
    got = exact_coverage(base,query,sl,ql,tau)
    assert (got['scores']>=tau).tolist()==[True,False,False,False]
    assert (got['qq_scores']>=tau).tolist()==[False,False,True,False]
    assert got['witness'][0]==1  # Best global witness outside, second-best valid inside.
    # Original official matrix operation yields the same combined S/Q decision.
    for c in np.unique(ql):
        si=np.flatnonzero(sl==c); qi=np.flatnonzero(ql==c)
        vectors=np.concatenate([base[si],query[qi]])
        actual,_=pairwise_cosine_similarity_batched(torch.tensor(vectors,device='cuda'),2)
        actual=np.asarray(actual.get())[len(si):]
        assert np.array_equal(actual>=tau,np.maximum(got['scores'][qi],got['qq_scores'][qi])>=tau)
    eq=exact_coverage(base[:1],query[:1],np.array([0]),np.array([0]),1.)
    assert eq['scores'][0]==1 and eq['fp64_checked'][0]
    write_json(out,dict(status='passed',cases=['cross-cluster global witness with valid second match',
        'Q-Q-only false deletion','empty historical cluster','threshold equality FP64',
        'official pairwise combined decisions on synthetic clusters']))


def worker(run, dataset):
    import ray
    from nemo_curator.backends.ray_actor_pool import RayActorPoolExecutor
    from baseline.incremental_dedup.nemo_native import init_ray, write_embeddings, make_workflow
    out=run/dataset;out.mkdir()
    cache=ROOT/'.cache/semantic_dedup_incremental'/run.name/dataset;cache.mkdir(parents=True)
    prior=ROOT/'V100/semantic_dedup_incremental'/DATA_RUNS[dataset]/dataset/'data'
    data=json.loads((prior/'DATA.json').read_text());src=Path(data['cache'])
    base=np.load(data['base_path'],mmap_mode='r');query=np.load(src/'query.npy');ids=np.load(src/'query_ids.npy')
    gt=np.load(src/'reference.npz');truth=gt['truth'];tau=TAUS[dataset]
    assert len(base)==1000000 and len(query)==10000 and np.all(ids[1:]>ids[:-1])
    assert sha_array(base)==data['base_sha256'] and sha_array(query)==data['query_sha256']
    assert sha_array(ids)==data['query_id_sha256'] and np.array_equal(truth,gt['score']>=tau)
    state=dict(status='running',pid=os.getpid(),dataset=dataset,tau=tau,source_sha256=source_manifest(),
        data_manifest=str(prior/'DATA.json'),data_manifest_sha256=sha_file(prior/'DATA.json'),
        reference_sha256=sha_file(src/'reference.npz'),configs=[])
    write_json(out/'RESULTS.json',state);client=None
    try:
        with Monitor(out/'GPU.jsonl'):
            rules(out/'RULES.json')
            history=cache/'history';qdir=cache/'query'
            write_embeddings(history,base,np.arange(len(base),dtype='i8'),0)
            write_embeddings(qdir,query,len(base)+ids,1)
            client=init_ray(run.name+'_'+dataset)
            for k in CLUSTERS:
                dest=out/f'k{k}';dest.mkdir()
                config=dict(n_clusters=k,status='running');state['configs'].append(config);write_json(out/'RESULTS.json',state)
                folder=cache/f'k{k}';folder.mkdir()
                wf=make_workflow(history,qdir,folder/'native',query.shape[1],k,1024,tau)
                print(dataset,k,'official kmeans',flush=True);start=time.perf_counter()
                wf._setup_directories()
                wf._run_kmeans_stage(RayActorPoolExecutor())
                config['diagnostic_kmeans_wall_s']=time.perf_counter()-start
                sl,ql,files=read_labels(folder/'native/kmeans_results',len(base),ids,k)
                np.savez_compressed(folder/'labels.npz',base=sl,query=ql,query_ids=ids)
                write_json(dest/'PARTITIONS.json',dict(cache_labels=str(folder/'labels.npz'),
                    labels_sha256=sha_file(folder/'labels.npz'),base_label_sha256=sha_array(sl),query_label_sha256=sha_array(ql),
                    files=files,all_ids_present_once=True,fit_input='S union Q',official_pairwise_run=False))
                print(dataset,k,'exact coverage',flush=True);start=time.perf_counter()
                exact=exact_coverage(base,query,sl,ql,tau)
                covered=exact['scores']>=tau;qq=exact['qq_scores']>=tau
                assert not (covered & ~truth).any(), 'Cross-set false positive: numerical/reference audit required'
                assert np.all(exact['scores'] <= gt['score']+1e-5)
                global_same=sl[gt['witness']]==ql
                assert np.all(covered[truth & global_same])
                valid=exact['witness']>=0
                assert np.array_equal(sl[exact['witness'][valid]],ql[valid])
                # Independent CPU FP64 witness verification on 32 rows, including misses.
                spots=np.linspace(0,len(query)-1,32,dtype=int)
                max_error=0.
                for i in spots:
                    si=np.flatnonzero(sl==ql[i])
                    if len(si):
                        score=float(np.max(base[si].astype('f8') @ query[i].astype('f8')))
                        max_error=max(max_error,abs(score-exact['scores'][i]))
                        assert (score>=tau)==bool(covered[i]) and abs(score-exact['scores'][i])<1e-5
                rows=[]
                for i,qid in enumerate(ids):
                    reason=('covered' if covered[i] else ('empty_S_cluster' if exact['counts'][i]==0 else 'matches_only_outside_cluster')) if truth[i] else 'reference_negative'
                    rows.append(dict(query_row_id=int(qid),cluster=int(ql[i]),reference_positive=int(truth[i]),
                        full_S_score=float(gt['score'][i]),full_S_witness=int(gt['witness'][i]),
                        full_S_witness_same_cluster=int(global_same[i]),historical_candidates=int(exact['counts'][i]),
                        cluster_S_score=float(exact['scores'][i]),cluster_S_witness=int(exact['witness'][i]),
                        covered=int(covered[i]),fp64_checked=int(exact['fp64_checked'][i]),reason=reason,
                        earlier_Q_score=float(exact['qq_scores'][i]),
                        earlier_Q_witness_row=int(ids[exact['qq_witness'][i]]) if exact['qq_witness'][i]>=0 else -1,
                        earlier_Q_fp64_checked=int(exact['qq_fp64_checked'][i]),
                        earlier_Q_only=int(qq[i] and not covered[i]),
                        potential_QQ_false_delete=int(qq[i] and not truth[i])))
                table(dest/'QUERIES.csv',rows)
                sc=np.bincount(sl,minlength=k);qc=np.bincount(ql,minlength=k)
                table(dest/'CLUSTERS.csv',[dict(cluster=c,history_rows=int(sc[c]),query_rows=int(qc[c])) for c in range(k)])
                config.update(status='complete',queries=len(query),positives=int(truth.sum()),covered=int(covered.sum()),
                    coverage=float(covered.sum()/truth.sum()),missed=int((truth & ~covered).sum()),
                    positive_empty_S_cluster=int((truth & (exact['counts']==0)).sum()),
                    positive_nonempty_cluster_miss=int((truth & ~covered & (exact['counts']>0)).sum()),
                    global_top1_same_cluster=int((truth & global_same).sum()),
                    rescued_by_other_S_match=int((covered & ~global_same).sum()),
                    negative_QQ_false_delete=int((~truth & qq).sum()),
                    positive_only_QQ_hit=int((truth & ~covered & qq).sum()),
                    mean_history_candidates=float(exact['counts'].mean()),
                    exact_cross_comparisons=int(exact['counts'].sum()),
                    joint_cluster_square_work=int(np.sum((sc+qc).astype('i8')**2)),
                    fp64_near_threshold_queries=int(exact['fp64_checked'].sum()),
                    cpu_fp64_spots=32,cpu_fp64_max_error=max_error,
                    queries_sha256=sha_file(dest/'QUERIES.csv'),
                    diagnostic_exact_coverage_wall_s=time.perf_counter()-start,
                    numerical_audit='passed',scope='Candidate coverage on this single observed official S+Q partition; not an E2E performance benchmark')
                write_json(out/'RESULTS.json',state)
                # Large intermediates belong only to this diagnostic. Labels and hashes remain.
                shutil.rmtree(folder/'native')
                print(dataset,k,'coverage',config['coverage'],'QQ false deletions',config['negative_QQ_false_delete'],flush=True)
            state['status']='complete'
    except BaseException:
        state.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        ray.shutdown()
        if client is not None:client.stop()
        write_json(out/'RESULTS.json',state)


def supervisor(run):
    hardware=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()
    parts=[x.strip() for x in hardware.split(',')];assert parts[-2:]==['0 MiB','0 %'],hardware
    run.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',pid=os.getpid(),started_unix=time.time(),gpu=0,gpu_uuid=parts[1],hardware=hardware,
        completed=[],kind='single-cluster candidate coverage diagnostic',source_sha256=source_manifest())
    write_json(run/'LOCK.json',dict(user_confirmed=True,confirmation='User approved implementing the single-cluster candidate coverage diagnostic.',
        base_rows=1000000,query_rows=10000,datasets=DATA_RUNS,tau=TAUS,n_clusters=CLUSTERS,
        fit_input='S union Q using the existing official NeMo KMeans stage, full-data fit, max_iter300/tol1e-4/seed100/n_init1',
        repetitions=1,metric='Positive Q with any qualifying S member in its own cluster / all positive Q',
        scope='Diagnostic: fixed-partition candidate coverage and potential Q-Q false deletions; no formal QPS or static-S adapted result',
        precision='Original normalized FP32; TF32 disabled; same-cluster max near tau +/-1e-4 resolved in FP64'))
    try:
        for dataset in DATA_RUNS:
            state['current']=dataset;write_json(run/'STATUS.json',state)
            with (run/f'{dataset}.log').open('x') as log:
                child=subprocess.Popen(['bash',str(ROOT/'baseline/incremental_dedup/run.sh'),'0','nemo','-B','-m',
                    'baseline.incremental_dedup.cluster_coverage','--run',str(run),'--dataset',dataset],cwd=ROOT,
                    stdout=log,stderr=subprocess.STDOUT)
                state['child_pid']=child.pid
                while True:
                    state['heartbeat_unix']=time.time();write_json(run/'STATUS.json',state)
                    try:code=child.wait(timeout=20);break
                    except subprocess.TimeoutExpired:pass
                if code:raise RuntimeError(f'{dataset} exited {code}')
            state['completed'].append(dataset)
        state.update(status='complete',current=None)
    except BaseException:
        state.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        state['finished_unix']=time.time();write_json(run/'STATUS.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--dataset',choices=list(DATA_RUNS));a=p.parse_args()
    if a.dataset:worker(a.run,a.dataset)
    else:supervisor(a.run)
