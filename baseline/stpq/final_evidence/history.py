"""Read-only historical comparisons and attribution for the paper."""
from .common import *
from .offline import verify_slots,check
from collections import Counter
def equal():
    pairs=[];detail=[];archive=rows(Y/'EQUAL_BYTES.csv')
    for d in DATASETS[4:]:
        base=next(z for z in old.locked(d+'/BUILD_1')['rows'] if z['path']=='F')
        assert base['state_hash']==prior.locked(d+'/DEV')['X']['state_hash']
        for path in ['F','S']:
            grid=old.locked(d+'/'+path+'_GRID')['rows']
            assert len(grid)==25
            case=[z for z in archive if z['dataset']==d and z['label']==path]
            assert len(case)==3 and all(x['match']=='True' for x in case)
            best=max(grid,key=lambda z:(z['recall'],-z['C'],-z['R']))
            ok=[r for r in grid if r['hit_total']>=97000]
            few=min(ok,key=lambda z:(z['scans'],z['C'],z['R']),default={})
            fast=max(ok,key=lambda z:z['qps'],default={})
            rec=dict(dataset=d,seed=100,partition=base['state_hash'],method='P8-'+path,
                     shape=best['s'],bytes=best['bytes'],L=32,bits=4992,nmse=case[0]['nmse'],RMSE=best['rmse'],
                     max_recall=best['recall'],C_at_max=best['C'],R_at_max=best['R'],eligible=len(ok))
            for name,point in [('min',few),('fast',fast)]:
                for k in ['C','R','scans','recall','qps']:rec[name+'_'+k]=point.get(k)
            pairs.append(rec)
            for r in grid:
                verify_slots(r,10000)
                assert r['bytes']==646970884 and r['L']==32
                check(r['rmse'],case[0]['rmse'])
                z=next((v for v in case if int(v['C'])==r['C'] and int(v['R'])==r['R']),{})
                if z:check(z['recall'],r['recall'])
                detail.append(dict(dataset=d,path=path,shape=r['s'],M=r['scans'],fp32=z.get('fp32'),
                    **{k:r[k] for k in ['C','R','L','U','A','S','recall','route_loss','local_loss','merge_loss','rerank_loss','qps']}))
    table('LAION_CASE',pairs);table('LAION_STAGES',detail)
    table('P76_NATIVE_ONLY',[x for x in rows(G/'MAIN.csv') if x['dataset'].startswith('LAION')])
    x,y=[a for a in pairs if a['dataset']=='LAION_S101']
    print('S101 F/S scan and S/F throughput',x['min_scans']/y['min_scans'],y['min_qps']/x['min_qps'])

def dedup():
    archive=rows(X/'DEDUP_TARGETS.csv')
    oldrows=[];logs=[]
    for d in WORK:
        run=old.locked(d+'/DEDUP')
        for req in old.locked(d+'/DEDUP_PLAN')['requests']:
            n=req['batch'];tau=req['tau'];g=req['target']
            query=run['stamp']['dataset']
            result=dict(dataset=query,batch=n,tau=tau,target=g,selection=run['stamp']['calibration'],version='P8-5/full')
            for win in ['cold','hot','stream'] if n==10000 else ['cold','hot']:
                z=next(v for v in archive if v['dataset']==query and int(v['batch'])==n and float(v['target'])==g and float(v['tau'])==tau and v['window']==win)
                for k,v in z.items():
                    if k not in ['dataset','batch','tau','target','selection','window']:result[win+'_'+k]=v
            oldrows.append(result)
        assert len(run['gt_hash'])==64
    assert len(oldrows)==18 and sum(v['cold_comparable']=='True' and v['hot_comparable']=='True' for v in oldrows)==10
    table('LEGACY_P8_DEDUP',oldrows)
def population():
    req=rows(OUT/'REQUESTS_75.csv');inst=rows(OUT/'INSTANCES_35.csv')
    out=[]
    for name,ds in [(d,[d]) for d in DATASETS]+[('priority',DATASETS[:4]),('LAION',DATASETS[4:]),('all',DATASETS)]:
        for scope,tests in [('first',[100]),('transfer',range(101,105)),('all',range(100,105))]:
            x=[v for v in req if v['dataset'] in ds and int(v['seed']) in tests]
            b=[v for v in inst if v['dataset'] in ds and int(v['seed']) in tests]
            ready=sum(v['ready']=='True' for v in b)
            a=sum(v['absolute']=='True' for v in x);j=sum(v['joint']=='True' for v in x)
            active=sum(v['status']!='REJECT' for v in x)
            out.append(dict(group=name,scope=scope,builds=len(b),ready=ready,reject=len(b)-ready,goals=len(x),
                recall=a,joint=j,conditional_denominator=active,conditional_recall=a/active if active else None,
                conditional_joint=j/active if active else None,within_B0=sum(v['within_B0']=='True' for v in b),
                within_max=sum(v['within_max']=='True' for v in b),
                same_point=sum(v['identical_path']=='True' for v in x),
                expanded=sum(v['expanded']=='True' for v in b)))
    table('COVERAGE',out)
    paired=[]
    for d in DATASETS:
        dev=prior.locked(d+'/DEV')
        for a in 'XY':
            rec=dev[a];rev=rec['review']
            for m in ['V2','V2-R']:
                paired.append(dict(dataset=d,training=a,algorithm=m,ntrain=rec['part']['ntrain'],trials=rec['parts'],
                    median_partition_s=np.median(rec['parts']),s=rec['log']['decision']['s'] if m=='V2' else rev['s'],
                    tier=rec['log']['tier'],shared_first_pass=True,
                    decision=rev['status'] if m=='V2-R' else 'initial',increment_s=rev['seconds'] if m=='V2-R' else 0,
                    init=rec['part']['initial'],labels=rec['labels'],pca=rec['pca']))
    table('DEVELOPMENT_2X2',paired)
    table('FIXED_CONTROL',rows(Y/'FIXED_XY.csv'))
    table('P8_AUX_HISTORY',[dict(source=fn,**v) for fn in ['BATCH_SCALING.csv','QT_COMPARISON.csv','SHARING.csv'] for v in rows(W/fn)])
if __name__=='__main__':equal();dedup();population()
