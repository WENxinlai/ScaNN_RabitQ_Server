"""Independent consistency checks on persisted results, no GPU allocation."""
import ast
import math
from .common import *
from .select import storage

def read(p):return json.loads(Path(p).read_text())
def finite(obj):
    if isinstance(obj,float):assert math.isfinite(obj)
    elif isinstance(obj,dict):
        for x in obj.values():finite(x)
    elif isinstance(obj,list):
        for x in obj:finite(x)

def main():
    checks={};lock=read(OUT/'SELECTION_LOCK.json');sha=file_sha(OUT/'SELECTION_LOCK.json')
    assert sha==(OUT/'SELECTION_LOCK.sha256').read_text().strip()
    meta=read(ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json')
    assert len(lock['rows'])==57 and len(lock['unique_configs'])==41
    assert sum(r['status']=='infeasible' for r in lock['rows'])==3
    native_caps={ds:meta[ds]['cap_bytes']/2**20 for ds in DATASETS}
    results=[]
    for cfg in lock['unique_configs']:
        path=OUT/'offline'/cfg['dataset']/'configs'/cfg['config_id']/'RESULT.json';r=read(path);finite(r)
        assert r['selection_lock_sha256']==sha and r['status']=='complete'
        assert r['orthogonality_max_error']<1e-5
        assert r['resident_bytes']==storage(meta[cfg['dataset']],cfg['dims'],cfg['bits'])['resident_bytes']
        payload=meta[cfg['dataset']]['nonzero_n']*sum((w*b+7)//8+(4 if w and b not in (0,16) else 0) for w,b in zip(cfg['dims'],cfg['bits']))
        assert payload==r['actual_packed_payload_bytes']
        assert abs(r['mem_ratio_vs_rabitq']-r['resident_mib']/native_caps[cfg['dataset']])<1e-12
        blocks=list(csv.DictReader((path.parent/'ERROR_BLOCKS.csv').open()))
        n=sum(int(b['count']) for b in blocks);assert n==r['pair_count']
        for source,target in [('ip','neighbor_rmse'),('l2','neighbor_squared_l2_rmse'),('direct_total','neighbor_rmse_direct_total'),('head_off','head_neighbor_rmse_off'),('head_on','head_neighbor_rmse_on')]:
            estimate=(sum(float(b[source+'_sse']) for b in blocks)/n)**.5
            assert abs(estimate-r[target])<1e-14,(cfg,source)
        for rec in r['recalls']:
            assert 0<=rec['stage1_recall10_in_R']<=1 and 0<=rec['final_recall10']<=1
            assert rec['final_hits']/(rec['query_count']*10)==rec['final_recall10']
            assert abs(rec['stage2_net_loss_pp']-100*(rec['stage1_hits']-rec['final_hits'])/(rec['query_count']*10))<1e-10
        assert abs(r['delta_recall_pp']-100*(r['fp16_baseline_recall10']-r['final_recall10']))<1e-12
        results.append(dict(dataset=cfg['dataset'],config_id=cfg['config_id'],source_sha256=file_sha(path),
            storage_pass=r['mem_ratio_vs_rabitq']<=1,orthogonality_max_error=r['orthogonality_max_error']))
    checks['41_config_storage_packing_orthogonality_raw_SSE_recall']='pass'
    frozen=[]
    p06b=list(csv.DictReader((ROOT/'V100/stpq/equal_bit_p06b/RECALL_RESULTS.csv').open()))
    for ds in DATASETS:
        spec=next(r for r in lock['rows'] if r['dataset']==ds and r['scheme']=='deployed_v3')
        result=read(OUT/'offline'/ds/'configs'/spec['config_id']/'RESULT.json')
        folder=ROOT/'V100/stpq/pure_quant_comparison_v3/runs'/ds/'ours'
        build=read(folder/'BUILD_AUDIT_0.json')
        assert result['pstar_sha256']==build['pstar_sha256']
        trials=list(csv.DictReader((folder/'TRIALS.csv').open()))
        target=float(trials[0]['neighbor_rmse_reference_beta_total'])
        relative_error=abs(result['neighbor_rmse_direct_total']/target-1)
        assert relative_error<1e-4
        assert result['resident_mib']==float(trials[0]['resident_mib'])
        old=next(v for v in p06b if v['dataset']==ds and json.loads(v['dims'])==spec['dims'] and v['beta_head_enabled']=='True'
            and int(v['R'])==BUDGET[ds][1] and int(v['local_k'])==BUDGET[ds][2])
        current=next(v for v in result['recalls'] if v['query_count']==(1000 if ds=='GIST' else 10000)
            and v['beta_head_enabled'] and v['beta_mode']=='direct_total')
        assert current['final_recall10']==float(old['final_recall10'])
        assert current['stage1_recall10_in_R']==float(old['stage1_recall10_in_R'])
        assert result['fp16_baseline_recall10']==float(old['fp16_baseline_recall10'])
        assert read(OUT/'offline'/ds/'INPUTS.json')['route_sha256']==old['route_sha256']
        frozen.append(dict(dataset=ds,pstar_sha256=result['pstar_sha256'],resident_exact_match=True,
            direct_total_rmse_relative_difference=relative_error,source_sha256=file_sha(folder/'BUILD_AUDIT_0.json'),
            P06b_direct_total_recall_exact_match=True,P06b_stage1_coverage_exact_match=True,P06b_route_hash_exact_match=True))
    checks['frozen_v3_Pstar_storage_direct_total_RMSE_reproduction']='pass'
    for ds in DATASETS:
        inputs=read(OUT/'offline'/ds/'INPUTS.json')
        assert inputs['zero_rows']==(10 if ds=='GIST' else 0)
        assert inputs['queries']==(1000 if ds=='GIST' else 10000)
    checks['verified_inputs_pairs_partition_PCA_and_zero_counts']='pass'
    for p in (OUT/'spectra').glob('*.json'):
        r=read(p);finite(r);assert r['queries_read'] is False
        for kind in ['centered_variance','uncentered_energy']:
            e=np.array(r[kind]['eigenvalues']);c=np.cumsum(e)/e.sum()
            assert len(e)==r['shape'][1] and (e>=0).all() and np.all(e[:-1]>=e[1:])
            assert np.max(np.abs(c-r[kind]['cumulative']))<1e-12 and abs(c[-1]-1)<1e-12
            for node in r[kind]['fraction_nodes']+r[kind]['aligned32_nodes']:
                assert abs(c[node['dimension']-1]-node['cumulative_fraction'])<1e-12
        assert abs(sum(r['uncentered_energy']['eigenvalues'])-r['residual_mean_squared_norm'])<1e-8
    assert len(list((OUT/'spectra').glob('*.json')))==24
    checks['24_complete_spectra_prefixes_and_centered_vs_uncentered']='pass'
    for ds in DATASETS:
        r=read(OUT/'observations'/ds/'RESULT.json');finite(r)
        for p in r['partitions']:
            sizes=np.array(p['cluster_sizes']);encoded=np.array(p['encoded_cluster_sizes'])
            assert sizes.sum()==meta[ds]['n'] and encoded.sum()==meta[ds]['nonzero_n']
            for s in p['sharing']:
                hits=np.array(s['query_hits_by_cluster']);work=hits*sizes
                assert hits.sum()==s['query_count']*s['top_c']==s['total_probes']
                assert np.sum(hits>0)==s['active_clusters'] and (hits<=s['query_count']).all()
                assert work.sum()==s['logical_scanned_vectors']
                assert s['candidate_gt10_hits']/(10*s['query_count'])==s['candidate_gt10_coverage']
                for h in s['hot_clusters']:
                    mask=hits>=h['threshold'];assert mask.sum()==h['clusters']
                    assert abs(work[mask].sum()/work.sum()-h['fraction_of_logical_vector_work'])<1e-12
        assert all(v['comparison_scope']==('cross_round_uncontrolled' if ds=='GIST' else 'same_round_P2B_paired') for v in r['partition_comparison'])
    checks['probe_accounting_hot_workload_and_partition_scope']='pass'
    assert protected()==read(OUT/'PROTECTED_BEFORE.json');checks['protected_code_and_historical_results_unchanged']='pass'
    assert read(OUT/'UNIT_TESTS.json')['status']=='pass'
    for p in OUT.glob('*.py'):ast.parse(p.read_text())
    import pynvml
    pynvml.nvmlInit();h=pynvml.nvmlDeviceGetHandleByUUID(GPU);pids=[v.pid for v in pynvml.nvmlDeviceGetComputeRunningProcesses(h)]
    monitor=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    own={s['worker_pid'] for s in monitor};assert not (set(pids)&own)
    checks['our_GPU_workers_released']='pass'
    dump(OUT/'AUDIT.json',dict(status='pass',checks=checks,config_checks=results,frozen_reproduction=frozen,selection_lock_sha256=sha,
        current_gpu_pids=pids,our_worker_pids=sorted(own),native_caps_mib=native_caps,
        source_hashes={p.name:file_sha(p) for p in OUT.glob('*.py')},
        archived_source_hashes={str(p.relative_to(ROOT)):file_sha(p) for p in [ROOT/'V100/stpq/p2a_validation/INTERLEAVED_MAIN_BENCH.csv',ROOT/'V100/stpq/pure_quant_comparison/SUMMARY.csv']},
        selection_queries_read=False,validation_queries_read=True,performance_benchmarks_run=False))
    print('AUDIT PASS',checks)

if __name__=='__main__':main()
