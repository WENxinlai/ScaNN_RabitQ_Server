"""Raw-query Q-to-fixed-S evaluation: preserve every query, including duplicates."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import numpy as np
from baseline.incremental_dedup.common import (
    ROOT, DATA, Monitor, normalize, read_vectors, reference, exact_top1,
    sha_array, sha_file, source_manifest, write_json)

CALIBRATION = ROOT / 'V100/semantic_dedup_incremental/20261022_calibration_v1'
TAUS = dict(LAION=.35, T2I=.55, SIFT=.95)
BATCHES = dict(LAION=[100, 1000, 10000], T2I=[100, 1000, 10000], SIFT=[100, 1000])


def select_queries(raw, pool, calibration_ids, target):
    assert np.all(pool[1:] > pool[:-1])
    assert not np.intersect1d(pool, calibration_ids).size
    assert len(pool) >= target
    ids = pool[:target].copy()
    return normalize(raw[ids]), ids


def threshold_review(run):
    rows = []; sources = []
    for dataset, tau in TAUS.items():
        manifest = CALIBRATION / dataset / 'CALIBRATION.json'
        cal = json.loads(manifest.read_text())
        path = Path(cal['cache']) / 'calibration_reference.npz'
        scores = np.load(path)['score']
        for threshold in cal['candidate_thresholds']:
            count = int((scores >= threshold).sum())
            rows.append(dict(dataset=dataset, tau=threshold, calibration_queries=len(scores),
                positives=count, positive_fraction=count/len(scores),
                within_1e4=int((abs(scores-threshold)<=1e-4).sum()),
                selected=threshold==tau))
        sources.append(dict(dataset=dataset, manifest=str(manifest), manifest_sha256=sha_file(manifest),
            reference=str(path), reference_sha256=sha_file(path)))
    with (run/'THRESHOLD_REVIEW.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    write_json(run/'THRESHOLD_REVIEW.json',dict(sources=sources,
        selected=TAUS,selection='Keep prior thresholds: raw independent calibration has sufficient positive and negative examples. No test-performance selection.',
        scope='Numerical vector-threshold matching; human semantic duplicate validity has not been established.'))


def prepare(run, dataset):
    out = run/dataset/'data'; out.mkdir(parents=True, exist_ok=False)
    cache = ROOT/'.cache/semantic_dedup_incremental'/run.name/dataset
    cache.mkdir(parents=True, exist_ok=False)
    lock = json.loads((run/'LOCK.json').read_text()); assert lock['user_confirmed']
    cal = json.loads((CALIBRATION/dataset/'CALIBRATION.json').read_text())
    calcache = Path(cal['cache'])
    record = dict(status='running', dataset=dataset, pid=os.getpid(), cache=str(cache),
        task='independent Q-to-fixed-S decisions', within_batch_dedup=False,
        source_sha256=source_manifest(), source_files=cal['source_files'])
    write_json(out/'DATA.json', record)
    try:
        with Monitor(out/'GPU.jsonl'):
            started = time.perf_counter()
            for name, expected in cal['source_files'].items():
                assert sha_file(ROOT/name)==expected, f'Source changed: {name}'
            base_path=calcache/'base.npy'; base=np.load(base_path,mmap_mode='r')
            assert sha_array(base)==cal['base_sha256']
            pool=np.load(calcache/'test_pool_ids.npy'); calibration_ids=np.load(calcache/'calibration_ids.npy')
            assert sha_array(pool)==cal['test_pool_id_sha256']
            raw=read_vectors(ROOT/DATA[dataset][1])
            all_sift = lock.get('query_selection_mode') == 'all_sift_queries'
            if all_sift:
                assert dataset == 'SIFT' and len(raw) == 10000
                assert lock['batches'][dataset] == [10000]
                pool = np.arange(len(raw), dtype=np.int64)
                ids = pool.copy()
                query = normalize(raw)
            else:
                query,ids=select_queries(raw,pool,calibration_ids,max(lock['batches'][dataset]))
            tau=lock['tau'][dataset]
            print(dataset, 'raw queries',len(query),'full-S reference',flush=True)
            gt=reference(base,query,[tau]); truth=gt['score']>=tau
            spots=np.linspace(0,len(query)-1,32,dtype=int)
            fp64, witness=exact_top1(base,query[spots],dtype='float64',query_tile=32)
            assert np.max(abs(fp64-gt['score'][spots]))<1e-5
            assert np.array_equal(fp64>=tau,truth[spots])
            np.save(cache/'query.npy',query);np.save(cache/'query_ids.npy',ids)
            np.savez(cache/'reference.npz',**gt,truth=truth)
            with (out/'REFERENCE.csv').open('x') as f:
                w=csv.writer(f,lineterminator='\n')
                w.writerow(['query_row_id','max_fp32','resolved_score','base_row_id','fp64_checked','delete'])
                w.writerows(zip(ids,gt['score_fp32'],gt['score'],gt['witness'],gt['fp64_checked'],truth))
            record.update(status='complete',base_path=str(base_path),base_sha256=cal['base_sha256'],
                base_rows=len(base), source_dimension=query.shape[1],pool_count=len(pool),
                calibration_count=len(calibration_ids),calibration_ids_disjoint=not all_sift,
                calibration_overlap_count=int(np.intersect1d(ids,calibration_ids).size),
                pool_id_sha256=sha_array(pool),query_sha256=sha_array(query),query_id_sha256=sha_array(ids),
                selected=len(query), selection=('All 10000 original SIFT query rows; includes prior 2000 calibration queries; tau fixed at .95 without recalibration' if all_sift else 'Ascending original IDs, prefix of existing calibration-disjoint test pool; no within-Q filtering'),
                tau=tau,fp64_spot_check=dict(count=32,max_error=float(np.max(abs(fp64-gt['score'][spots]))),
                    witness_equal=int((witness==gt['witness'][spots]).sum()),decisions_equal=True),
                preparation_and_reference_s=time.perf_counter()-started,
                batches=[dict(requested=b,status='ready',available=len(query),positives=int(truth[:b].sum()))
                         for b in lock['batches'][dataset]])
    except BaseException:
        record.update(status='failed',traceback=traceback.format_exc()); raise
    finally:
        write_json(out/'DATA.json',record)


def run_all(run, gpu):
    run.mkdir(parents=True,exist_ok=False)
    hardware=subprocess.check_output(['nvidia-smi',f'--id={gpu}',
        '--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()
    parts=[p.strip() for p in hardware.split(',')]
    assert parts[-2:]==['0 MiB','0 %'],hardware
    previous=json.loads((ROOT/'V100/semantic_dedup_incremental/20261022_formal_v1/LOCK.json').read_text())
    lock=dict(previous,tau=TAUS,batches=BATCHES,gpu=int(gpu),methods=['ours'],within_batch_dedup=False,
        task='raw-query cross-set Q-to-fixed-S',date='2026-10-24',
        confirmation='User requested rerun of Ours on all three datasets under the clarified Q-S-only protocol; prior confirmed thresholds, metrics, timing and search grid retained.',
        query_selection='Existing independent test pool sorted by original row ID, nested batch prefixes',
        initial_build='Fresh S index per dataset; reused across all its requests',
        timed_boundary='Normalized FP32 Q in host memory to complete deletion flags in host memory')
    write_json(run/'LOCK.json',lock)
    threshold_review(run)
    state=dict(status='running',pid=os.getpid(),started_unix=time.time(),gpu=int(gpu),gpu_uuid=parts[1],
        hardware=hardware,completed=[],current=None,source_sha256=source_manifest(),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write_json(run/'STATUS.json',state)
    try:
        for dataset in ['LAION','T2I','SIFT']:
            for phase in ['prepare','ours']:
                label=dataset+'_'+phase;state['current']=label;write_json(run/'STATUS.json',state)
                args=['-B','-m','baseline.incremental_dedup.cross_set','--mode','prepare','--dataset',dataset,'--run',str(run)] if phase=='prepare' else [
                    '-B','-m','baseline.incremental_dedup.measure','--method','ours','--dataset',dataset,'--run',str(run)]
                with (run/(label+'.log')).open('x') as log:
                    child=subprocess.Popen(['bash',str(ROOT/'baseline/incremental_dedup/run.sh'),str(gpu),phase,*args],
                        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    state['child_pid']=child.pid
                    while True:
                        state['heartbeat_unix']=time.time();write_json(run/'STATUS.json',state)
                        try:
                            code=child.wait(timeout=30);break
                        except subprocess.TimeoutExpired:
                            pass
                    if code:raise RuntimeError(f'{label} exited {code}')
                state['completed'].append(label)
        state['current']='audit_and_plot';write_json(run/'STATUS.json',state)
        subprocess.run(['bash',str(ROOT/'baseline/incremental_dedup/run.sh'),str(gpu),'prepare','-B','-m',
            'baseline.incremental_dedup.cross_set_report','--run',str(run)],cwd=ROOT,check=True)
        state.update(status='complete',current=None,finished_unix=time.time())
    except BaseException:
        state.update(status='failed',traceback=traceback.format_exc(),finished_unix=time.time());raise
    finally:
        write_json(run/'STATUS.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--gpu',default='0')
    p.add_argument('--mode',choices=['run','prepare'],default='run');p.add_argument('--dataset',choices=list(TAUS))
    a=p.parse_args()
    if a.mode=='prepare':
        assert a.dataset;prepare(a.run,a.dataset)
    else:run_all(a.run,a.gpu)
