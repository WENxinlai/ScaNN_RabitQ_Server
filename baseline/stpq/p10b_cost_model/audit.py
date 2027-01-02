"""Integrity and lineage. All historical evidence is read-only."""
import subprocess
from .results import *
from .transfer import design

def provenance():
    stages={P7:'P7',H:'P7.5',V/'p7_6_budget/run_20261226_01':'P7.6',P85:'P8.5',
         V/'p9_quant_baselines/run_20261228_01':'P9',P95:'P9.5',A4:'P10-A'}
    out=[]
    for root,label in stages.items():
        revision=subprocess.check_output(['git','log','-1','--format=%H','--',root/'REPORT.md'],text=True).strip()
        base=CODE.parent/root.parent.name
        def add(p,kind,role):
            p=Path(p);h=sha(p);f=str(p.relative_to(ROOT))
            orig=subprocess.check_output(['git','show',revision+':'+f])
            assert hashlib.sha256(orig).hexdigest()==h,f
            out.append(dict(version=label,commit=revision,classification=kind,role=role,file=f,sha256=h))
        add(root/'REPORT.md','historical','scope only')
        for k in ['AUDIT.json','LOCK.json','EXPERIMENT_LOCK.json','PROTOCOL.md']:
            if (root/k).exists():add(root/k,'historical','protocol or audit')
        if root==P85:
            for name in ['p8_system/evaluate.py','p4_mode_a/api.py','p4_mode_a/cuda/fused_fp16.cu',
                         'p4_mode_a/cuda/stage1_fp16_exclude.cu','p6_3bc_fused/backend.py',
                         'p6_3bc_fused/encoder.cu','../query_kernels/routing.py']:
                path=(CODE.parent/name).resolve()
                add(path,'source','P8.5 query or encoding path')
        code={'P7':['engine.py','micro.py','formal.py','model.py','common.py'],'P7.5':['rules.py','ranking.py'],
              'P7.6':['prefix.py','selector.py'],'P8.5':['evaluate.py','worker.py'],'P9':['accuracy.py'],
              'P9.5':['smq.py','model.json','build.py'],'P10-A':['reuse.py','query.py']}
        for name in code[label]:add(base/name,'source','definition or implementation')
        if root==P7:add(root/'DEVICE_MODEL.json','strict','synthetic 72 / NNLS')
        if root==H:
            for n in ('PREDICTION_CHECK','COST_RANK','RANK_POINTS'):add(root/(n+'.csv'),'historical','native partition diagnosis only')
        for d in DS:
            if root==P7:add(root/d/'TEST_READ.json','strict','query, GT hash')
            if root==H:
                for k in ['INPUT','TRACE']:add(root/d/(k+'.json'),'historical','P7.5 features')
            if root==P85:
                for k in ['INPUT','BUILD_1',*locked('LOCK')['inputs'][d]['archive']]:
                    add(root/d/(k+'.json'),'strict','state or discovery only')
            if root==P95:add(root/d/'QUERY_DONE.json','strict','query / GT')
            if root==A4:add(root/d/'ANN.json','historical','ID checks only')
            for j in range(1,6):
                if root==A4:add(root/d/f'verify_{j}.json','strict','A4 equivalence')
                if root==P95:
                    for k in ['EQ','P']:add(root/d/f'{k}_{j}.json','strict','state or replay')
    write('REUSE_MANIFEST',out)
    return len(out)

def run():
    for p in OUT.rglob('*.sha256'):locked(str(p.relative_to(OUT).with_suffix('')))
    for k,v in locked('LOCK')['files'].items():assert sha(ROOT/k)==v
    count=provenance()
    stats=summarize()
    matched=[];diffs=[];stability=[];inputs=[]
    for z in locked('DECISIONS'):
        d=z['dataset'];j=z['seed']-99
        h=read(A4/d/f'verify_{j}.json')['checks']
        assert all(h['full']['checks'].values()) and h['full']['history_sha']==z['history_sha']
        p=ref.locked(d+f'/P_{j}')
        assert h['A2']['hashes']==p['hashes'] and p['state_hash']==z['state']
        f=locked('LOCK')['inputs'][d];a=read(P7/d/'TEST_READ.json')
        assert [a[k] for k in ['query','gt','top100']]==[f[k] for k in ['query','gt10','gt100']]
        assert read(H/d/'INPUT.json')['base_hash']==f['base']
        inputs.append(dict(dataset=d,seed=z['seed'],base=f['base'],query=a['query'],gt10=a['gt'],
                    snapshot=z['state'],centers=p['centers'],labels=p['labels'],pca=p['pca'],mapping=p['mapping'],
                    index=ref.hashobj(p['hashes']),history=z['history_sha'],A4_checks=True))
    write('INPUTS',inputs)
    # Use V100 synthetic records as a loopback check, not a second GPU.
    import ast
    data=[dict(x,s=ast.literal_eval(x['s'])) for x in rows(OUT/'DISCOVERY.csv')]
    for r in data:
        for k in ['batch','C','R','L']:r[k]=int(r[k])
        for k in ['recall','median']:r[k]=float(r[k])
    control=evaluate(data,read(P7/'DEVICE_MODEL.json'))
    assert len(control)==12
    for d in DS:
        get=lambda name:[tuple(x[k] for k in ['target','shape','C','R','qps']) for x in control
                         if x['dataset']==d and x['model']==name]
        assert get('refit')==get('direct')
    for d in DS:
        state0=ref.locked(d+'/P_1')
        assert locked(d+'/INDEX_'+'_'.join(map(str,state0['s'])))['hashes']==state0['hashes']
        re={key(x):x for x in locked(d+'/RETEST')['rows']}
        for x in read(A4/d/'ANN.json')['raw']:
            if x['s'] and key(x) in re:
                same=re[key(x)]['id_sha']==x['id_hash']
                matched.append(dict(dataset=d,s=x['s'],C=x['C'],R=x['R'],id_match=same))
        for r in rows(OUT/'RETEST.csv'):
            if r['dataset']==d and float(r['recall'])!=float(r['discovered']):diffs.append([d,r['s'],r['C'],r['R']])
    for policy in POLICIES:
        z=[r for r in rows(OUT/'SELECTION_STABILITY.csv') if r['policy']==policy]
        assert len(z)==20
        stability.append(dict(policy=policy,**{k:sum(int(r[k]) for r in z) for k in ('same_shape','same_CR','same_tuple','n')}))
    write('STABILITY_SUMMARY',stability)
    assert len(rows(OUT/'RAW_TRIALS.csv'))==3720+12*sum(r['retested'] for r in stats.values())
    assert all(r['rho_matches']=='True' for r in rows(OUT/'RANK_AUDIT.csv'))
    assert len(rows(OUT/'STRATEGY_COMPARISON.csv'))==90
    assert all(x['id_match'] for x in matched)
    assert not diffs
    log=dict(frozen=locked('LOCK')['reference'],state_matches=20,original_decisions_exact=20,manifest=count,
           datasets=stats,calibration_loopback=True,matched_A4_points=matched,discovery_vs_retest_recall_changes=diffs,CM11_fit_exact=True,
           historical_rank_groups=72,synthetic=72,training_real_points=0,hardware_transfer='NOT_MEASURED',
           notes=['same-device paired retest only','limited replay pool','historical discovery only for four original shapes'],
           stability=stability,results=rows(OUT/'SUMMARY.csv'),file_hashes={p.name:sha(p) for p in sorted(OUT.glob('*.csv'))})
    (OUT/'AUDIT.json').write_text(packed(log))
    print('source files',count,'matched',matched,'discovery changes',diffs)
if __name__=='__main__':run()
