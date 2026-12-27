"""Check run integrity and separate execution from scientific acceptance."""
from .common import *
from collections import Counter
import ast
def tab(k):return rows(OUT/(k+'.csv'))
def validate():
    verify_sources()
    lock=locked('LOCK')
    assert sha(OUT/'PROTOCOL.md')==sha(CODE/'PROTOCOL.md')==lock['protocol']
    assert all(sha(CODE/k)==v for k,v in lock['gpu_files'].items())
    assert sha(Y/'LOCK.json')==lock['P85_lock'] and sha(X/'EXPERIMENT_LOCK.json')==lock['P8_lock']
    assert lock['version']==prior.locked('DECISION_LOCK')
    stamps=list(OUT.rglob('*.sha256'))
    for s in stamps:assert sha(s.with_suffix('.json'))==s.read_text().strip()
    for row in tab('SOURCE_MANIFEST'):assert sha(ROOT/row['source'])==row['source_sha']
    workers=tab('WORKERS')
    assert len(workers)==4 and all(int(x['code'])==0 and float(x['time'])>lock['start'] for x in workers)
    count=0
    for t,delta in sorted((float(x[k]),n) for x in workers for k,n in [('time',1),('end',-1)]):
        count+=delta
        assert 0<=count<=2
    assert not count
    usage=read(loc('USAGE'))
    assert (usage['new_C'],usage['new_D'],usage['formal_hot'],usage['formal_cold'],usage['retests'])==(26,281,20,20,6)
    dims={'MAIN':15,'REQUESTS_75':75,'INSTANCES_35':35,'BUILD_PAIRS':35,'BUILD':7,'SEED_DIAG':13,
          'LAION_CASE':6,'REJECTIONS':7,'LAION_STAGES':150,'SEED_GRID':306,'LEGACY_P8_DEDUP':18,
          'DIAG_HITS':287,'DEDUP_DISCOVERY':52,'DEDUP_TRIALS':48,'FIXED_CONTROL':21,'DEVELOPMENT_2X2':28}
    for name,n in dims.items():assert len(tab(name))==n,(name,n)
    coverage={}
    for c in tab('COVERAGE'):
        coverage[c['group']+'_'+c['scope']]=[int(c[k]) for k in ['goals','recall','joint','ready','reject','same_point','expanded']]
    assert coverage['priority_first']==[6,6,6,4,0,3,0]
    assert coverage['priority_all']==[30,30,20,20,0,13,0]
    assert coverage['priority_transfer']==[24,24,14,16,0,10,0]
    assert coverage['LAION_all'][:5]==[45,22,20,8,7]
    assert coverage['all_all'][:5]==[75,52,40,28,7]
    assert all(x['within_max']=='True' for x in tab('INSTANCES_35') if x['ready']=='True')
    assert all(x['within_B0']=='True' for x in tab('INSTANCES_35') if x['dataset'] in DATASETS[:4])
    assert all(int(x['P_N_pairs'])==5 and float(x['P_N_hi'])<1 for x in tab('BUILD')[:4])
    assert all(float(x['N_lo'])>1 for x in tab('MAIN')[:6])
    assert sum(v['fp32']!='' for v in tab('LAION_STAGES'))==18
    for v in tab('LAION_STAGES'):
        assert abs(sum(float(v[a]) for a in ['recall','route_loss','local_loss','merge_loss','rerank_loss'])-1)<1e-10
    for x in tab('REJECTIONS'):
        assert x['max_h_prefix']==x['inferred_max_not_replayed']=='True'
        assert x['tier1']==x['tier2']=='no_common_shape'
        assert int(x['max_h'])==224 and int(x['h256_min_bytes'])>int(x['Bmax'])
        f=[v for v in tab('REQUESTS_75') if v['dataset']==x['dataset'] and v['seed']==x['seed']]
        assert len(f)==3 and all(v['status']=='REJECT' and v['ref_s']=='[224, 64, 224]' and float(v['ref_recall'])>=float(v['target']) for v in f)
    for d in WORK:
        t=locked(d+'/TEST');plan=locked(d+'/POINTS');s=lock['C'][d]
        assert t['gt']==s['gt'] and t['source']==s['stamp']
        assert t['time']>plan['time'] and t['point_hash']==sha(loc(d+'/POINTS'))
        for k,v in [('P',plan['grid']),('N',s['native'])]:
            assert sorted(x['C'] for x in v)==TCS
            eligible=[x for x in v if x['precision']>=.999 and x['recall']>=s['target']]
            assert min(eligible,key=lambda x:(x['seconds'],x['C'],x['R']))==plan['points'][k]
        for j in range(6):
            z=locked(d+'/ROUND_'+str(j));assert z['time']>t['time']
            assert ''.join(v['method'] for v in z['rows'])==('NP' if j%2 else 'PN')
            for x in z['rows']:
                assert x['cold']==x['hot'] and x['online']['flags_hash']==x['flags_hash']
                assert x['index_bytes']==sum(x['inventory'].values()) and x['gpu_verify_bytes']==s['stamp']['fp32_verification_gpu_bytes']
                if x['method']=='P':
                    assert x['part']['ntrain']==512000 and x['part']['seed']==100
                    assert x['index_bytes']<=s['native'][0]['bytes']*6//5
    for d in DIAG:
        a=lock['D'][d];st=locked(d+'/STATE');pay=locked(d+'/RETEST');u=locked(d+'/POINTS')
        assert a['state']==st['state'] and sha(Y/d/'T2_PLAN.json')==a['source']
        assert pay['time']>u['time'] and pay['uuid']==prior.locked(d+'/T2_PAIRED')['uuid']
        assert sorted((v['s'],v['C'],v['R']) for v in pay['rows'])==sorted(tuple(z[1:]) for z in u['items'])
        for tag in prior.locked(d+'/T2_PLAN')['files']:
            r=prior.locked(d+'/'+tag)
            q=locked(d+'/NEW_'+tag[3:])
            assert q['inventory']==r['inventory'] and q['uuid']==r['uuid']
        each=Counter(x['s'] for x in tab('SEED_GRID') if x['dataset']==d)
        assert list(each.values())==[51]*3
    assert len([x for x in tab('SEED_DIAG') if x['recovered']=='True'])==2
    assert all(x['status']=='PASS' for x in tab('DEDUP'))
    assert sum(int(x['points']) for x in tab('POOL'))==993
    assert not any(x['winner']=='False' and x['ties_best']=='True' for x in tab('POOL'))
    unique=sum(len(prior.locked(d+f'/T{j}_PAIRED')['rows']) for d in DATASETS for j in range(1,6))
    assert unique==113
    for p in CODE.glob('*.py'):ast.parse(p.read_text())
    for p in (OUT/'figures').glob('*.pdf'):
        assert p.read_bytes().startswith(b'%PDF-') and p.with_suffix('.png').read_bytes().startswith(b'\x89PNG')
    assert len(list((OUT/'figures').glob('*.pdf')))==7
    artifacts={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='AUDIT.json' and 'logs' not in p.parts}
    assert not any(s.endswith(('.npy','.npz','.pt','.so','.o','.pyc')) for s in artifacts)
    git=lambda *args:subprocess.check_output(['git',*args],cwd=ROOT)
    protected=hashlib.sha256(git('diff','--binary','HEAD','--','.',':(exclude)baseline/stpq/final_evidence',':(exclude)V100/stpq/final_evidence')).hexdigest()
    assert protected=='1415e3ba5d70aa119cce7da1916f169c78f9ea630e3fb65fdf3678e9cbe3793a'
    dump(loc('AUDIT'),dict(execution='PASS',frozen_system='P8.5 Y + V2-R + V5G Gather',start_commit=REVS['P85'],
        protected_diff=protected,archived_source_checks='PASS',manifest_rows=len(tab('SOURCE_MANIFEST')),sealed_records=len(stamps),
        coverage_order=['targets','recall','joint','ready','reject','same point','expanded'],counts=coverage,
        shape_checks=dims,statuses=dict(Counter(r['status'] for r in tab('REQUESTS_75'))),
        historic=dict(discovery_pool=993,paired_paths=unique,build_attempts=105,ann_native=91,ann_appendix=903,
                      equal_byte_points=150,FP32_replay=18,dedup_requests=18,dedup_common=10,native_C_reused=26,D_reused_in_pool=25),
        method=dict(priority_first='PASS',priority_build='PASS',priority_recall='PASS',priority_joint='FAIL 20/30 vs 29/30',
                    LAION='7/15 rejected, 22/45 recall and 20/45 joint',C_quality='PASS both workloads all rounds',
                    C_speed='Cohere both, LAION hot only',D='2/3 recovered on two cases. Original gate unchanged.'),
        usage=usage,limits=['Initial archived selection is unchanged.','Discovery can span sessions, paired ratios never do.',
         'Two selected cross-set tasks. LAION selection is retrospective.','No measured counterfactual for five missing replay traces.',
         'GPU peak sampling period 10 ms. Host maximum is a process high-water mark.','Limited grids for historical seeds 101-104.'],
        code={p.name:sha(p) for p in sorted(CODE.iterdir()) if p.is_file()},artifacts=artifacts))
    print('Audit passed',len(artifacts),'artifacts',usage)
if __name__=='__main__':validate()
