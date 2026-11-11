"""Skip record exact matching; validate each configuration against original on the same graph."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np

from baseline.incremental_dedup.common import ROOT, Monitor, metrics, sha_array, sha_file, write_json
from baseline.incremental_dedup.measure import save_flags
from baseline.dedup_extensions.memory import MemoryMonitor
from baseline.dedup_extensions.worker import audit_diag


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--job',required=True);a=p.parse_args()
    lock=json.loads((a.run/'LOCK.json').read_text());assert lock['user_confirmed']
    for filename,digest in lock['source_sha256'].items():assert sha_file(filename)==digest,filename
    official=json.loads((a.run/'OFFICIAL_SOURCES.json').read_text())
    for patch in official['patches']:assert sha_file(patch['patched'])==patch['patched_sha256']
    job=next(x for x in lock['jobs'] if x['name']==a.job)
    assert job['method']=='semhash'
    from baseline.dedup_extensions.semhash_skip_exact import validate_equivalence
    os.sched_setaffinity(0,set(lock['cpus']))
    out=a.run/a.job;out.mkdir(exist_ok=False)
    cache=ROOT/'.cache/semantic_dedup_incremental'/a.run.name/a.job
    cache.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',job=job,pid=os.getpid(),configs=[],lock_sha256=sha_file(a.run/'LOCK.json'),
        adapter_sha256={str(f):sha_file(f) for f in (ROOT/'baseline/dedup_extensions').glob('*.py')},
        cpu_affinity=sorted(os.sched_getaffinity(0)))
    try:
        with Monitor(out/'GPU.jsonl'),MemoryMonitor(out/'RSS.jsonl'):
            data=json.loads((a.run/'DATA.json').read_text())
            start=time.perf_counter();base=np.load(data['base_path']);query=np.load(data['query_path'])
            load_s=time.perf_counter()-start
            assert sha_array(base)==data['base_sha256'] and sha_array(query)==data['query_sha256']
            assert sha_file(data['reference_path'])==data['reference_sha256']
            truth=np.load(data['reference_path'])['truth']
            if job['method']=='semhash':
                from baseline.dedup_extensions.semhash_skip_exact import SkipExactSemHashRunner
                runner=SkipExactSemHashRunner(base,job['parameter'])
                start=time.perf_counter();runner.instance.index.backend.index.save(str(cache/'index.usearch'))
                runner.preparation.update(index_save_s=time.perf_counter()-start,
                    index_bytes=(cache/'index.usearch').stat().st_size,index_sha256=sha_file(cache/'index.usearch'))
                knobs=lock['expansion_search']
            else:
                from baseline.dedup_extensions.retest_adapters import CachedSemDeDupRunner
                runner=CachedSemDeDupRunner(base,job['parameter'],cache/'index')
                knobs=[job['parameter']]
                np.savez_compressed(out/'PARTITION_METADATA.npz',centers=runner.centers,labels=runner.labels)
            state['preparation']=dict(host_data_load_s=load_s,**runner.preparation)
            write_json(out/'RESULTS.json',state)
            for batch in lock['batches']:
                q=np.ascontiguousarray(query[:batch]);qids=np.arange(batch)
                for knob in knobs:
                    config=dict(batch=batch,knob=knob,tau=lock['tau'],status='running',trials=[])
                    state['configs'].append(config);write_json(out/'RESULTS.json',state)
                    # Correctness-only original call, same graph; exclude its time.
                    native_flags,_,native_diag=runner.query_original(q,knob,lock['tau'])
                    save_flags(out/f'b{batch}_k{knob}_native_check.csv',qids,native_flags,truth[:batch],
                               native_diag['scores'],native_diag['witness'])
                    config['original_check_flags_sha256']=sha_array(native_flags)
                    for rep in range(-2,5):
                        print(a.job,batch,knob,rep,flush=True)
                        if job['method']=='semhash':
                            flags,elapsed,diag=runner.query(q,knob,lock['tau'])
                            assert runner.instance.index.backend.index.connectivity==job['parameter']
                            assert len(runner.instance.index.backend.index)==len(base)
                            audit=audit_diag(base,q,flags,diag,lock['tau'])
                            audit.update(validate_equivalence(flags,diag,native_flags,native_diag))
                            runner.assert_original_unchanged()
                        else:
                            flags,elapsed,diag=runner.query(q,lock['tau'])
                            audit=runner.audit(q,flags,diag,lock['tau']) if rep==-2 else {}
                            if rep==-2:
                                assert runner.snapshot()==runner.fingerprint
                                audit['static_cache_unchanged']=True
                                config['validation']=audit
                            config['workload']=dict(touched_clusters=diag['touched_clusters'],
                                dense_matrix_entries=diag['dense_matrix_entries'])
                        save_flags(out/f'b{batch}_k{knob}_r{rep}.csv',qids,flags,truth[:batch],
                            diag['scores'] if 'witness' in diag else None,diag.get('witness'))
                        config['trials'].append(dict(rep=rep,warmup=rep<0,seconds=elapsed,qps=batch/elapsed,
                            **metrics(flags,truth[:batch]),audit=audit))
                        write_json(out/'RESULTS.json',state)
                    measured=[t for t in config['trials'] if not t['warmup']]
                    times=[t['seconds'] for t in measured]
                    config.update(status='complete',median_s=float(np.median(times)),
                        q1_s=float(np.quantile(times,.25)),q3_s=float(np.quantile(times,.75)),
                        recall=float(np.median([t['recall'] for t in measured])),
                        recall_min=min(t['recall'] for t in measured),recall_max=max(t['recall'] for t in measured),
                        precision_min=min(t['precision'] for t in measured),
                        precision_gate_pass=all(t['precision']>=lock['precision_gate'] for t in measured))
                    config['qps']=batch/config['median_s'];write_json(out/'RESULTS.json',state)
            if job['method']=='semdedup':
                assert runner.snapshot()==runner.fingerprint
                state['all_batches_static_cache_unchanged']=True
            for filename,digest in lock['source_sha256'].items():assert sha_file(filename)==digest,filename
            state['status']='complete'
    except BaseException:
        state.update(status='failed',traceback=traceback.format_exc());raise
    finally:write_json(out/'RESULTS.json',state)


if __name__=='__main__':main()
