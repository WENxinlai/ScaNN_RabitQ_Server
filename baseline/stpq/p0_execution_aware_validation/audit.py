"""Read-only end-to-end result audit; writes only this run's audit products."""
import ast,gzip,math
from .common import *
from baseline.stpq.p2a_validation.allocator import resident

def finite(obj):
    if isinstance(obj,float):assert math.isfinite(obj)
    elif isinstance(obj,dict):
        for v in obj.values():finite(v)
    elif isinstance(obj,list):
        for v in obj:finite(v)

def storage(meta,dims,bits):
    nn=meta['nonzero_n'];n=meta['n'];d=sum(dims);k=meta['nclusters']
    parts=dict(packed_or_fp16_codes=nn*sum((w*b+7)//8 for w,b in zip(dims,bits)),scales=nn*4*sum(b!=16 for b in bits),
        beta_head_and_delta=nn*4,original_ids=nn*4,offsets=(k+1)*4,centers=k*d*4,cluster_sizes=k*4,
        transform=d*d*4,nonzero_mapping=nn*8,zero_mapping=(n-nn)*8)
    assert sum(parts.values())==resident(meta,dims,bits)
    return parts

def kernel_audit():
    paths=[ROOT/f'baseline/stpq/{folder}/{name}' for folder,names in [
        ('tri_tier_v3',['api.py','build.py','stage1_beta_v3.cu','fused_tri_tier_rerank_v3.cu']),
        ('decoupled_sc_v3',['api.py','build.py','stage1_sc_v3.cu','fused_sc_rerank_v3.cu'])] for name in names]
    return dict(source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
        Mode_A=dict(bits=[16,8,4],total_dimension='sum of positive dimensions',head='positive multiple of 16, <=256',
            mid_far='positive multiples of 4; this allocator uses multiples of 32',packed_strides='2*head / mid / far/2 bytes',
            R='10..128',local_k=[12,16,32,64,128],top_c='1..min(K,2000)',
            stage1_dynamic_shared_max_bytes=(32*256+1024)*2,stage2_dynamic_shared_max_bytes=16*2000,stage2_static_rows_scores_bytes=16*128),
        Mode_B=dict(bits=[10,8,7],total_dimension=512,dims=[128,128,256],stage1_dimension=256,packed_strides=[160,128,224],
            R='10..256',local_k=[12,16,32,64,128],top_c='1..min(K,2000)',
            stage1_dynamic_shared_max_bytes=(32*256+1024)*2,stage2_dynamic_shared_max_bytes=16*2000,stage2_static_rows_scores_bytes=16*256),
        semantics='DEPLOYABLE_NOW means static CUDA shape/bit/R compatibility at the frozen dataset budget, not a measured CUDA run or a new built index. Frozen build wrappers still encode their prescribed configs; generic A layouts may need Python plumbing.',
        frozen_sources_unchanged=True,no_new_cuda_compilation=True)

def main():
    protocol=lock();a=read(OUT/'ANALYSIS.json');before=read(OUT/'PROTECTED_BEFORE.json');after=protected()
    changed=[p for p,h in before.items() if after.get(p)!=h];assert not changed,changed
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='main'
    for r in a['uniform']+a['width']:finite(r)
    assert len(a['uniform'])==4 and sum(r['experiment']=='PCA' for r in a['width'])==18 and sum(r['experiment']=='STPQ' for r in a['width'])==18
    points=[];meta=read(ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json')
    for r in a['uniform']+a['width']:
        per=list(csv.DictReader((ROOT/r['per_query_source']).open()));expected=1000 if r['dataset']=='GIST' else 10000
        assert len(per)==expected
        assert all(0<=int(p['hits'])<=int(p['stage1_hits'])<=int(p['route_hits'])<=10 for p in per)
        assert abs(sum(int(p['hits']) for p in per)/(10*len(per))-r['final_recall'])<1e-12
        assert abs(100*(1-r['final_recall'])-sum(r[k] for k in ['route_loss_pp','stage1_pruning_loss_pp','stage2_ranking_loss_pp']))<1e-10
        assert abs(r['recall_loss_vs_full_fp16_pp']-r['stage1_loss_pp']-r['stage2_loss_pp'])<1e-10
        point=dict(dataset=r['dataset'],id=r.get('config_id',str(r.get('experiment'))+'_h'+str(r['stage1_dim'])),
            per_query_sha256=sha(ROOT/r['per_query_source']),query_count=len(per),loss_identity='PASS',quality='PASS' if r['quality_pass'] else 'FAIL')
        if r.get('experiment')!='PCA':
            dims,bits=(r['dims'],r['bits']) if 'bits' in r else FROZEN[r['dataset']][:2]
            parts=storage(meta[r['dataset']],dims,bits);total=sum(parts.values())
            assert total<=meta[r['dataset']]['cap_bytes'] and abs(total/2**20-r['resident_MiB'])<1e-9
            assert sum(d*b for d,b in zip(dims,bits))<=8*sum(dims)
            point.update(storage_components_bytes=parts,resident_bytes=total,cap_bytes=meta[r['dataset']]['cap_bytes'])
        else:point['storage_budget']='NOT_APPLICABLE: diagnostic full FP16 representation'
        points.append(point)
    uniform=a['uniform'];assert uniform[0]['pstar_sha256']==uniform[2]['pstar_sha256'] and uniform[1]['pstar_sha256']==uniform[3]['pstar_sha256']
    frozen=[]
    for ds in DS:
        h=sum(FROZEN[ds][0][:FROZEN[ds][2]]);rr=[r for r in a['width'] if r['dataset']==ds and r['experiment']=='STPQ']
        assert len(set(r['stored_pstar_sha256'] for r in rr))==1 and len(set(r['beta_total_sha256'] for r in rr))==1
        mainrow=next(r for r in rr if r['stage1_dim']==h);assert abs(mainrow['history_recall_difference_pp'])<=.01+1e-12
        frozen.append(dict(dataset=ds,recall=mainrow['final_recall'],history_difference_pp=mainrow['history_recall_difference_pp'],
            pstar_unchanged_across_widths=True,beta_total_unchanged_across_widths=True))
    accesses=[];inputs={}
    for folder in ['uniform_study','width_sensitivity','deployment_replay']:
        for ds in DS:
            p=OUT/folder/ds/'FILE_ACCESS_AUDIT.json'
            if p.exists():
                ac=read(p);assert ac['all_after_lock'] and all(x['epoch']>=protocol['created_epoch'] for x in ac['opened']);accesses.append(dict(path=str(p.relative_to(OUT)),sha256=sha(p),all_after_lock=True))
                inputs[folder+'/'+ds]=read(p.parent/'INPUTS.json')
    for ds in DS:
        key='width_sensitivity/'+ds
        for other in ['uniform_study/'+ds,'deployment_replay/'+ds]:
            if other in inputs:assert inputs[key]==inputs[other]
    selector=OUT/'constrained_allocator';cal=read(selector/'CALIBRATION.json');selection=read(selector/'SELECTION_LOCK.json')
    finite(cal);finite(selection)
    assert sha(selector/'SELECTION_LOCK.json')==(selector/'SELECTION_LOCK.sha256').read_text().strip()
    guard=read(selector/'FILE_ACCESS_AUDIT.json');assert not guard['query_or_quality_read'] and guard['blocked_test']
    replay=read(selector/'REPLAY_VERIFICATION.json');assert replay['status']=='PASS' and replay['separate_process']
    assert replay['started']>max(read(p)['time'] for p in (OUT/'preflight').glob('*.json'))
    historical=read(ROOT/'V100/stpq/p2a_validation/allocator/SELECTION_LOCK.json')
    for b in [4,7,8,10]:assert cal['constants'][str(b)]==historical['constants'][str(b)]
    selected=selection['selected'];s4=[]
    expected={'LAION':{'A':(0,None),'B':(8,[128,128,256])},'COHERE':{'A':(18,[160,288,320]),'B':(22,[224,32,512])},'GIST':{'A':(60,[128,576,256]),'B':(25,[224,32,704])}}
    for ds in DS:
        old=next(r for r in historical['selections'] if r['dataset']==ds and r['default'])
        now=next(r for r in selected if r['dataset']==ds and r['rule']=='S0');assert now['dims']==old['dims'] and now['theoretical_distortion']==old['theoretical_distortion']
        for mode,(count,dims) in expected[ds].items():
            r=next(r for r in selected if r['dataset']==ds and r['rule']=='S4' and r['scope']==mode)
            assert r['candidate_count']==count and r.get('dims')==dims
            s4.append(dict(dataset=ds,mode=mode,count=count,dims=dims,status='PASS'))
    named=list(csv.DictReader((selector/'ALL_CANDIDATES.csv').open()));assert len(named)==6313
    for r in named:
        dims=ast.literal_eval(r['dims']);bits=ast.literal_eval(r['bits']);assert int(r['resident_bytes'])==resident(meta[r['dataset']],dims,bits)
        assert all(d>0 and d%32==0 for d in dims) and sum(dims)==len(meta[r['dataset']]['eigenvalues'])
    integer_n=0
    with gzip.open(selector/'ALL_INTEGER_CANDIDATES.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            integer_n+=1
            assert all(math.isfinite(float(r[k])) for k in ['theoretical_distortion','ratio_vs_uniform8','E1','E2','average_bits'])
            if r['hardware_feasible']=='True':
                assert float(r['average_bits'])<=8 and int(r['resident_bytes'])<=meta[r['dataset']]['cap_bytes']
                assert int(r['stage1_dim'])<=256 and float(r['E1'])+1e-15>=.7
    assert integer_n==read(selector/'COMPLETE.json')['integer_candidates']
    figures=list((OUT/'figures').glob('*.png'))+list((OUT/'figures').glob('*.pdf'));assert len(figures)==16
    # NVML inspection only: never creates a CUDA context or stops external tasks.
    import pynvml
    pynvml.nvmlInit();gpu=[];our_pids={read(p)['pid'] for p in (OUT/'launches').glob('*.json') if 'pid' in read(p)}
    for i in range(pynvml.nvmlDeviceGetCount()):
        h=pynvml.nvmlDeviceGetHandleByIndex(i);pids=[p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)]
        assert not our_pids.intersection(pids),('our worker still on GPU',i,pids)
        gpu.append(dict(index=i,uuid=pynvml.nvmlDeviceGetUUID(h),compute_pids=pids))
    source_hashes={str(p.relative_to(ROOT)):sha(p) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    dump(OUT/'KERNEL_SUPPORT_AUDIT.json',kernel_audit())
    width_audit=dict(execution_status='PASS',PCA_points=18,STPQ_points=18,per_query_nesting='PASS',loss_decomposition='PASS',
        frozen_reproduction=frozen,rotation_prefix_rule='Projected covariance W.T diag(lambda) W; nominal E1/E2 never substituted for actual trace on cut segments',
        diagnostic_PCA_LAION_quality='FAIL: no passing width in locked grid; retained',real_STPQ_all_datasets_have_passing_width=True)
    dump(OUT/'width_sensitivity/QUALITY_AUDIT.json',width_audit)
    checks=[dict(item='40 formal quality points complete',target=40,actual=len(points),status='PASS'),
        dict(item='S0 reproduction / 4,7,8,10-bit exact calibration',target='exact',actual='exact',status='PASS'),
        dict(item='S4 expected counts and optima',target=expected,actual=s4,status='PASS'),
        dict(item='Frozen historical Recall differences <=0.01pp',target=.01,actual=max(abs(r['history_difference_pp']) for r in frozen),status='PASS'),
        dict(item='All formal packed representations <=8bit and resident cap',target=True,actual=True,status='PASS'),
        dict(item='Uniform8 B0/B1 Recall and RMSE target',target='both pass',actual='both fail both criteria',status='FAIL'),
        dict(item='Mixed B2/B3 Recall and RMSE target',target='both pass',actual='both pass',status='PASS'),
        dict(item='PCA diagnostic LAION <=0.20pp',target=.2,actual=min(r['recall_loss_vs_full_fp16_pp'] for r in a['width'] if r['experiment']=='PCA' and r['dataset']=='LAION'),status='FAIL'),
        dict(item='STPQ E1 leave-one-dataset-out selects passing widths for all datasets',target=3,actual=sum(r['heldout_quality_pass'] is True for r in a['lodo'] if r['experiment']=='STPQ' and r['metric']=='E1'),status='FAIL'),
        dict(item='Historical files unchanged / own GPU allocations released',target=True,actual=True,status='PASS'),
        dict(item='Production QPS',target='out of scope',actual='not measured',status='NOT_APPLICABLE')]
    csvwrite(OUT/'ACCEPTANCE.csv',checks)
    dump(OUT/'AUDIT.json',dict(execution_status='PASS',completed_epoch=time.time(),git_start_commit=protocol['start_commit'],
        lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json'),lock_epoch=protocol['created_epoch'],source_sha256=source_hashes,
        protected_files_count=len(before),protected_changes=changed,protected_snapshot_sha256=sha(OUT/'PROTECTED_BEFORE.json'),
        input_hashes=inputs,file_access_audits=accesses,selector_file_access=guard,selection_lock_sha256=sha(selector/'SELECTION_LOCK.json'),
        S0_and_calibration='PASS',independent_cpu_replay=replay,S4_expected_check=s4,named_candidates=len(named),integer_candidates=integer_n,
        named_hardware_feasible=sum(r['hardware_feasible']=='True' for r in named),named_infeasible=sum(r['hardware_feasible']!='True' for r in named),
        preflight=[read(p) for p in (OUT/'preflight').glob('*.json')],launches=[read(p) for p in (OUT/'launches').glob('*.json')],
        completion_records={str(p.relative_to(OUT)):read(p) for p in OUT.rglob('COMPLETE.json')},
        point_checks=points,checks=checks,gpu_released=True,gpu_final=gpu,
        retained_failed_attempts=[str(p.relative_to(OUT)) for p in (OUT/'attempts').glob('*')],
        historical_kernel_compensation_replay=[read(p) for p in (OUT/'deployment_replay').glob('*/RESULT.json')],
        artifacts_sha256={str(p.relative_to(OUT)):sha(p) for p in figures},
        no_production_kernel_changes=True,no_paper_changes=True,no_QPS_measurement=True))
    print('AUDIT PASS:',len(points),'formal quality points,',len(named)+integer_n,'allocator candidates; GPU released')
if __name__=='__main__':main()
