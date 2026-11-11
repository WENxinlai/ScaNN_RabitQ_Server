"""One method per process; approved SIFT fixed-history host-to-host sweep."""
import argparse
import csv
import json
import os
from pathlib import Path
import resource
import shutil
import statistics
import time
import traceback
import numpy as np

from baseline.incremental_dedup.common import ROOT, Monitor, metrics, precision, sha_array, sha_file, source_manifest, write_json
from baseline.incremental_dedup.measure import save_flags
from baseline.dedup_extensions.memory import MemoryMonitor


def native_scores(folder, base, query, flags, out):
    import pandas as pd
    qids=len(base)+np.arange(len(query))
    rows=[]
    for path in (folder/'native/pairwise_results').glob('*.parquet'):
        frame=pd.read_parquet(path,filters=[('id','>=',len(base))])
        if len(frame): rows.append(frame)
    frame=pd.concat(rows)
    assert len(frame)==len(query) and frame.id.is_unique
    frame=frame.set_index('id').loc[qids]
    scores=frame.cosine_sim_score.to_numpy();witness=frame.max_id.to_numpy()
    assert np.array_equal(flags,scores>=.95)
    assert np.all((witness[flags]>=0)&(witness[flags]<len(base)))
    frame.to_csv(out,lineterminator='\n')
    return dict(scores=scores,witness=witness)


def audit_diag(base,query,flags,diag,tau):
    if 'witness' not in diag: return dict(positive_witness_count=0,note='SemDeDup maxima audited against exact partition scores on first trial')
    witness=diag['witness'];valid=np.flatnonzero(flags)
    assert np.all((witness[valid]>=0)&(witness[valid]<len(base)))
    worst=0.;threshold_disagreements=0
    for lo in range(0,len(valid),256):
        ids=valid[lo:lo+256]
        exact=np.einsum('ij,ij->i',query[ids].astype('f8'),base[witness[ids]].astype('f8'))
        worst=max(worst,float(np.max(np.abs(exact-diag['scores'][ids]))))
        threshold_disagreements+=int((exact<tau).sum())
    assert worst<5e-6
    return dict(positive_witness_count=len(valid),max_fp64_score_error=worst,
                fp64_below_threshold=threshold_disagreements)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--method',choices=['ours','semhash','semdedup','nemo'],required=True);a=p.parse_args()
    lock=json.loads((a.run/'LOCK.json').read_text());assert lock['user_confirmed']
    os.sched_setaffinity(0,set(lock['cpus']))
    out=a.run/a.method;out.mkdir(exist_ok=False)
    cache=ROOT/'.cache/semantic_dedup_incremental'/a.run.name/a.method;cache.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',method=a.method,pid=os.getpid(),configs=[],lock_sha256=sha_file(a.run/'LOCK.json'),
        source_sha256=source_manifest(),adapter_sha256={str(f):sha_file(f) for f in (ROOT/'baseline/dedup_extensions').glob('*') if f.is_file()},
        cpu_affinity=sorted(os.sched_getaffinity(0)))
    client=None
    try:
        with Monitor(out/'GPU.jsonl'), MemoryMonitor(out/'RSS.jsonl'):
            data=json.loads((a.run/'DATA.json').read_text())
            start=time.perf_counter();base=np.load(data['base_path']);query=np.load(data['query_path'])
            load_s=time.perf_counter()-start
            gt=np.load(data['reference_path']);truth=gt['truth']
            assert sha_array(base)==data['base_sha256'] and sha_array(query)==data['query_sha256']
            assert np.array_equal(gt['truth'],gt['score']>=.95)
            if a.method=='ours':
                from baseline.incremental_dedup.ours import OursRunner
                runner=OursRunner(base,'SIFT')
                state['preparation']=runner.preparation
            elif a.method=='semhash':
                from baseline.dedup_extensions.semhash_adapter import SemHashRunner
                runner=SemHashRunner(base);state['preparation']=runner.preparation
                start=time.perf_counter();runner.instance.index.backend.index.save(str(cache/'index.usearch'))
                state['preparation'].update(index_save_s=time.perf_counter()-start,index_bytes=(cache/'index.usearch').stat().st_size,
                    index_sha256=sha_file(cache/'index.usearch'))
            elif a.method=='semdedup':
                from baseline.dedup_extensions.semdedup_adapter import SemDeDupRunner
                runner=SemDeDupRunner(base);state['preparation']=runner.preparation
            else:
                from baseline.incremental_dedup.nemo_native import init_ray,write_embeddings,execute
                from nemo_curator.stages.deduplication.semantic import pairwise
                assert 'nemo_overlay' in pairwise.__file__
                start=time.perf_counter();client=init_ray(a.run.name+'_nemo');init_s=time.perf_counter()-start
                history=cache/'history';start=time.perf_counter()
                write_embeddings(history,base,np.arange(len(base)),0)
                state['preparation']=dict(ray_initialization_s=init_s,history_serialization_s=time.perf_counter()-start,
                                          original_vectors_bytes=int(base.nbytes),original_vectors_location='CPU and parquet')
            state['preparation']['host_data_load_s']=load_s
            state['preparation']['cpu_self_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
            write_json(out/'RESULTS.json',state)
            for batch in lock['batches']:
                q=np.ascontiguousarray(query[:batch]);qids=np.arange(batch)
                for knob in lock['sweeps'][a.method]:
                    config=dict(batch=batch,knob=knob,tau=.95,status='running',trials=[])
                    state['configs'].append(config);write_json(out/'RESULTS.json',state)
                    for rep in range(-2,5):
                        stem=f'b{batch}_k{knob}_r{rep}';folder=cache/stem
                        print(a.method,stem,flush=True)
                        if a.method=='ours':
                            flags,seconds,raw=runner.query(q,knob,.95)
                            diag=dict(scores=raw[2].cpu().numpy(),witness=raw[3].cpu().numpy())
                            if rep==-2:
                                expected,_,ref=runner.query(q,knob,.95,reference=True)
                                import torch
                                assert torch.equal(raw[0],ref[0]) and torch.equal(raw[1],ref[1]) and np.array_equal(flags,expected)
                                config['reference_compatibility']='IDs/scores/flags equal';del ref
                        elif a.method=='semhash':
                            flags,seconds,diag=runner.query(q,knob,.95)
                        elif a.method=='semdedup':
                            flags,seconds,diag=runner.query(q,knob,.95,folder)
                            config['cluster_parameters']=runner.last_cluster_parameters
                            if rep==-2:
                                from baseline.incremental_dedup.cluster_coverage import exact_coverage
                                lab=diag['labels'];exact=exact_coverage(base,q,lab[:len(base)],lab[len(base):],.95)
                                assert np.array_equal(flags,exact['scores']>=.95)
                                config['partition_exact_audit']='all query scores/decisions verified'
                                np.savez_compressed(cache/f'b{batch}_k{knob}_audit_labels.npz',base=lab[:len(base)],query=lab[len(base):])
                        else:
                            flags,_,seconds,_=execute(history,q,len(base)+qids,folder,knob,1024,.95)
                            diag=native_scores(folder,base,q,flags,out/f'{stem}_scores.csv')
                        audit=audit_diag(base,q,flags,diag,.95)
                        save_flags(out/f'{stem}.csv',qids,flags,truth[:batch],
                            diag['scores'] if 'witness' in diag else None,diag.get('witness'))
                        trial=dict(rep=rep,warmup=rep<0,seconds=seconds,qps=batch/seconds,
                            **metrics(flags,truth[:batch]),audit=audit,
                            cpu_self_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
                        config['trials'].append(trial);write_json(out/'RESULTS.json',state)
                        if folder.exists():
                            # Only this trial's newly generated intermediates; outputs already persisted.
                            assert folder.parent==cache and not folder.is_symlink()
                            shutil.rmtree(folder)
                    measured=[t for t in config['trials'] if not t['warmup']]
                    tt=[t['seconds'] for t in measured]
                    config.update(status='complete',median_s=statistics.median(tt),q1_s=float(np.quantile(tt,.25)),q3_s=float(np.quantile(tt,.75)),
                        recall=statistics.median(t['recall'] for t in measured),recall_min=min(t['recall'] for t in measured),
                        recall_max=max(t['recall'] for t in measured),
                        precision_min=min(t['precision'] for t in measured) if all(t['precision'] is not None for t in measured) else None,
                        precision_gate_pass=all(t['precision'] is not None and t['precision']>=.999 for t in measured))
                    config['qps']=batch/config['median_s'];write_json(out/'RESULTS.json',state)
            state['status']='complete'
    except BaseException:
        state.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        if client is not None:
            import ray
            ray.shutdown();client.stop()
        write_json(out/'RESULTS.json',state)


if __name__=='__main__':main()
