"""Trace evidence to specific rows, including failed requests and historical controls."""
from .common import *
from functools import lru_cache
import ast
@lru_cache(None)
def file_sha(x):return sha(x)
ann='GPU FP32 batch to GPU original IDs, all query steps'
build='GPU normalized FP32 to synchronized ready index'
cold='host embeddings to flags and retained offsets, fresh build or ready index'
def manifest():
    out=[];meta=locked('LOCK');ann_inputs={x['dataset']:x for x in meta['ann']}
    assert rows(X/'INPUTS.csv')==meta['ann']
    def add(claim,d,seed,path,key,boundary,contrast,split='',state='',paired=False,
            kind='archive',note='',source=None):
        s=source or ann_inputs.get(d,{})
        rev=next((REVS[k] for k,p in [('P85',Y),('P8',X),('P76',G)] if path.is_relative_to(p)),None)
        out.append(dict(claim=claim,dataset=d,seed=seed,source=rel(path),source_sha=file_sha(path),row_key=key,
            commit=rev or ('see LOCK and AUDIT' if path.is_relative_to(OUT) else 'prior snapshot'),
            origin=kind,paired_retest=paired,boundary=boundary,comparison=contrast,split=split,partition=state,
            base_sha=s.get('base_sha'),query_sha=s.get('query_sha'),gt_sha=s.get('GT_sha'),query_ids=s.get('test_ids'),
            queries=s.get('queries'),note=note))
    for d in DATASETS:
        root=Y/d
        x=ann_inputs[d]
        add('inputs',d,'all',X/'INPUTS.csv',d,'Top10 input stamps','P8.5 vs P8',note='LAION keys denote random splits for ANN')
        test=old.locked(d+'/TEST')
        add('inputs',d,'all',X/d/'TEST.json','query and gt','runtime normalized batch and Top100','ANN',source=dict(x,GT_sha=test['gt'],query_sha=test['query']))
        add('train',d,100,root/'DEV.json','X,Y','partition with stable layout','full vs 512000 and V2 vs V2-R',note='shared V2 decisions, separate review cost')
        add('train',d,100,Y/'FIXED_XY.csv',d,ann,'same shape X vs Y',note='diagnostic')
        add('ann',d,137,X/d/'N_GRID.json','rows, C',ann,'individual, discovery','8-bit','cuVS native')
        add('appendix',d,'archived',X/'AUX_GRID.csv',d+' / method, parameters','original baseline runner','Flat, PQ16/32, CAGRA',
            kind='descriptive only',note='protocols differ, see lineage in AUX_GRID. No paired CI.')
    for x in rows(OUT/'BUILD_PAIRS.csv'):
        d=x['dataset'];seed=int(x['seed']);j=seed-99
        file=Y/d/f'BUILD_{j}.json'
        for k in 'PFN':
            add('build',d,seed if k!='N' else 137,file,'rows.path='+k,build,'P vs F and N',x.get(k+'_split','8-bit'),
                x[k+'_labels'],kind='archive, paired round',note='ready='+x[k+'_ready'])
        v=prior.locked(d+f'/T{j}_PLAN')
        for src in v['files']:
            add('grid',d,seed,Y/d/(src+'.json'),'rows.s,C,R',ann,'same-partition pool',src,x['P_labels'])
        if any(a['origin'].startswith('control') for a in v['grid']):
            add('grid',d,seed,Y/d/'DIAG.json','Y.control',ann,'identical control reused',state=x['P_labels'])
    for x in rows(OUT/'REQUESTS_75.csv'):
        d=x['dataset'];seed=int(x['seed']);j=seed-99;st=x['partition']
        info='goal='+x['target']+' '+x['scope']
        add('retention',d,seed,Y/d/f'T{j}_PLAN.json',info+' final.selected',ann,'P vs B vs fixed reference',x['shapes'],st)
        add('retention',d,seed,Y/d/f'T{j}_PAIRED.json',info+' via PLAN keys (s,C,R)',ann,
            'P vs same-partition winner '+x['winner']+(' and cuVS individual' if j==1 else ''),x['shape'],st,x['P_qps']!='',
            kind='derived from archive',note=x['status']+(', same point' if x['identical_path']=='True' else ''))
    for x in rows(OUT/'LAION_CASE.csv'):
        d=x['dataset'];k=x['method'][-1]
        for src,rowkey in [(X/d/(k+'_GRID.json'),'rows by C,R'),(Y/'EQUAL_BYTES.csv',d+' '+k+' C,R')]:
            add('equal_bytes',d,100,src,rowkey,ann+' and untimed diagnostic','P8 F vs S',x['shape'],x['partition'],note='full training. RMSE uses true Top100 pairs')
    for x in rows(OUT/'REJECTIONS.csv'):
        d=x['dataset'];n=int(x['seed'])
        add('reject',d,n,Y/d/f'BUILD_{n-99}.json','P.log.tiers.visits','selection only','Y/V2-R','no index',x['state'],kind='derived from archive',note=x['gap'] or 'DEV state match')
    for d in DIAG:
        for src in sorted((OUT/d).glob('NEW_*.json'))+[loc(d+'/RETEST'),Y/d/'T2_PLAN.json']:
            add('diagnostic',d,101,src,'rows by s,C,R or grid',ann,'P vs same-partition fixed winner',
                meta['D'][d]['shapes'],meta['D'][d]['state'],src.stem=='RETEST','new' if src.is_relative_to(OUT) else 'archive')
    for d in WORK:
        s=meta['C'][d];z=s['stamp'];t=locked(d+'/TEST')
        src=dict(base_sha=z['source_hash'],test_ids=z['test_ids'],queries=10000,query_sha=t['query'],GT_sha=t['gt'])
        for a in rows(OUT/'LEGACY_P8_DEDUP.csv'):
            if a['dataset']==z['dataset']:
                add('legacy',z['dataset'],100,X/'DEDUP_TARGETS.csv',str([a[k] for k in ['dataset','batch','tau','target']]),cold,'P8-5 F vs N',
                    paired=a['cold_comparable']=='True',source=dict(src,queries=a['batch']),note='prefix of the same 10K test IDs for cold and hot. Hash is for the full parent batch. Stream uses distinct samples.')
        add('dedup',z['dataset'],137,X/d/'DEDUP_PLAN.json','N, 10K tau='+str(s['tau']),'online validation','native discovery',
            source=dict(src,test_ids=z['validation_ids'],query_sha=locked(d+'/POINTS')['validation_q'],GT_sha=locked(d+'/POINTS')['validation_gt']),note='parent raw and validation IDs checked. Old validation score hash unavailable.')
        add('dedup',z['dataset'],100,loc(d+'/POINTS'),'grid, points','online validation','P8.5 candidate selection',kind='new',
            source=dict(src,test_ids=z['validation_ids'],query_sha=locked(d+'/POINTS')['validation_q'],GT_sha=locked(d+'/POINTS')['validation_gt']))
        for j in range(6):
            for v in locked(d+'/ROUND_'+str(j))['rows']:
                k=v['method']
                add('dedup',z['dataset'],100 if k=='P' else 137,loc(d+'/ROUND_'+str(j)),k+' cold/hot',cold,'P8.5 vs N',
                    v.get('s','8-bit'),v['labels'],j>0,'new','warmup' if not j else z['calibration'],src)
    for src in ['BATCH_SCALING.csv','QT_COMPARISON.csv','SHARING.csv']:
        add('batch','LAION old and COHERE','archive',W/src,'dataset, batch, method','old runner','batch and QT',kind='not comparable',note='different encoder and work points. No P8.5 pairing or common hash established.')
    add('old scanner','GIST SIFT old LAION','archive',ROOT/'V100/partition_opt/e2e/ALL_POINTS.csv','C in 32,48,64,96','FP16 full scan','historical partition comparison',kind='not comparable',note='Different task, no current input match')
    for d in DATASETS[4:]:
        add('native',d,137,G/'MAIN.csv',d+' V2',ann,'P7.6 only',state='native cuVS',note='Input lineage only, no paired ratio to P8.5')
    table('SOURCE_MANIFEST',out)
def points():
    # Export small per-query integer hit vectors as one hexadecimal digit per query.
    obs=[]
    for d in DIAG:
        for src in sorted((OUT/d).glob('NEW_*.json'))+[loc(d+'/RETEST')]:
            tag=src.stem;v=locked(d+'/'+tag)
            with np.load(TMP/d/(tag+'.npz')) as f:h=f['hits']
            assert ah(h)==v['hits_hash'] and h.shape==(len(v['rows']),1000) and h.max()<=10
            for z,a in zip(v['rows'],h):
                obs.append(dict(dataset=d,phase=tag,s=z['s'],C=z['C'],R=z['R'],hits=''.join(format(b,'x') for b in a)))
    table('DIAG_HITS',obs)
    allrows=[]
    for d in DIAG:
        for j in range(1,6):
            for x in prior.locked(d+f'/T{j}_PLAN')['grid']:
                allrows.append(dict(dataset=d,seed=99+j,**x))
    table('TRANSFER_GRID',allrows)
    for d in WORK:
        for j in range(1,6):
            v=locked(d+f'/ROUND_{j}')
            assert v['rows'][0]['uuid']==v['rows'][1]['uuid']
            assert all(q['cold_hot_disagreements']==0 and q['ready'] for q in v['rows'])

def summaries():
    # Discovery and independent timings must not share a confidence interval.
    oldrows=rows(OUT/'TRANSFER_GRID.csv')
    newrows=rows(OUT/'SEED_GRID.csv')
    detail=[]
    for item in rows(OUT/'SEED_DIAG.csv'):
        d=item['dataset'];goal=float(item['target'])
        short=item['scope']=='limited'
        shapes=prior.locked(d+f"/T{int(item['seed'])-99}_PLAN")['shapes']
        for role,s in shapes.items():
            group=[x for x in (oldrows if short else newrows) if x['dataset']==d and x['seed']==item['seed'] and ast.literal_eval(x['s'])==s]
            ok=[x for x in group if float(x['recall'])>=goal]
            pt=min(ok,key=lambda x:(-float(x['qps']),int(x['C']),int(x['R'])),default={})
            z={k:item[k] for k in ['dataset','seed','partition','target','scope']}
            z.update(role=role,shape=s,eligible=len(ok),grid=len(group),winner=tuple(s)==ast.literal_eval(item['winner']))
            for k in ['C','R','L','recall','qps','scans','bytes','U','A','S','session']:z[k]=pt.get(k)
            detail.append(z)
    table('SEED_BEST',detail)
    x=rows(OUT/'DEDUP_TRIALS.csv');q=[]
    for v in rows(OUT/'DEDUP.csv'):
        for k in 'PN':
            r=[t for t in x if t['method']==k and t['window']==v['window'] and t['dataset']==v['dataset'] and t['trial']!='0']
            row=dict(dataset=v['dataset'],window=v['window'],method=k,distinct_labels=len(set(t['labels'] for t in r)))
            for field in ('host_base_bytes','host_query_bytes','upload_bytes','download_bytes','gpu_verify_bytes','index_bytes','host_peak_kib','nvml_peak_mib','torch_peak_mib','seconds','partition_s','pca_s','encoding_s','calibration_s','review_s','query_upload_norm_ms','ann_ms','verify_filter_ms','output_ms'):
                vs=[float(t[field]) for t in r if t[field]]
                if vs:row[field]=np.median(vs)
            row['vectors_plus_index_mib']=(row['gpu_verify_bytes']+row['index_bytes'])/2**20
            row['peak_max_mib']=max(float(t['nvml_peak_mib']) for t in r)
            q.append(row)
    table('DEDUP_COST',q)
    e=[]
    for d in DATASETS[4:]:
        sel=next(z for z in old.locked(d+'/BUILD_1')['rows'] if z['path']=='F')['selection']
        visits=sel['tiers'][-1]['visits']
        assert sel['tier']==2 and len(visits)==1 and visits[0]['h']==192
        e.append(dict(dataset=d,path='P8-F',seed=100,first_scans=visits[0]['scans'],first_max=visits[0]['h'],visits=len(visits),
                      decision=sel['decision']['s'],source=rel(X/d/'BUILD_1.json')))
    table('ORIGINAL_WINDOW',e)
if __name__=='__main__':manifest();points();summaries()
