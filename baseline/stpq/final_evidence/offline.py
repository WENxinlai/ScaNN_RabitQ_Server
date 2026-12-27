"""Recalculate from observed slots, not from published aggregate ratios."""
from .common import *
from baseline.stpq.p8_5_transfer.collect import observed
from baseline.stpq.p7_5_auto_split.rules import space,pool as shortlist
from collections import Counter
import ast
def check(a,b):
    assert np.isclose(float(a),float(b),atol=1e-12,rtol=1e-12),(a,b)
def verify_slots(v,n):
    t=np.array(v['raw'])
    assert t.shape==(10,3) and t.min()>0 and n==v['batch']
    check(n/np.median(t.mean(1)),v['qps'])
    check(v['hit_total']/10/n,v['recall'])
def unpack(p):
    if not p:return None
    return tuple(p[0]),p[1],p[2]
def prefix(point,k):
    if not point:return {}
    v=point[0]
    return {k+'_'+a:v.get(a) for a in ('C','R','L','qps','recall','s','scans','bytes','U','A','S','median','q25','q75','hit_total')}
def paired(a,b,g):
    return matched(a,b) if passes(a,g) and passes(b,g) else {}
def budgets(d,j,row,info):
    inp=info['input'];fold=info['fold'];state=prior.CACHE/d/row['state']
    assert sha(state)==row['state_hash']
    with np.load(state) as z:ev=z['ev']
    hw=prior.locked('MODEL')
    tr=row['log']['tiers'][-1];vis=tr['visits']
    legal=space(ev,inp,120,hw)
    largest=max(s[0] for s in legal)
    bound=[s for s in legal if s[0]==largest]
    keeps=[s for s in shortlist(legal,fold['eta'],fold['limit'],vis[-1]['window'],'B') if s[0]==largest]
    detail=prior.locked(d+'/DEV')['Y']
    dev=detail['state_hash']==row['state_hash']
    names=detail['log']['tiers'][-1]['history'][-1]['selection'] if dev else None
    hist=detail['log']['tiers'][-1]['history'][-1]['replay'] if dev else []
    return dict(dataset=d,seed=j+99,state=row['state_hash'],tier1=row['log']['tiers'][0]['decision']['reason'],
        tier2=tr['decision']['reason'],Bmax=tr['cap'],h256_min_bytes=resident(inp['meta'],[256,32,224]),
        max_h=largest,legal_at_max=bound,derived_at_last_window=keeps,
        initial_h_max=vis[0]["h"],inferred_max_not_replayed=vis[0]["h"]<largest and vis[0]["n_replayed"]>0,
        max_h_prefix=any(a[0]==largest for v in vis for a in v['scans']),
        replay_counts=[v['n_replayed'] for v in vis],maxC=vis[-1]['maxC'],
        replay_ids_if_exact_DEV=names,replay_best=max((z['F'] for z in hist),default=None),
        gap=None if hist else 'identity of replayed split and quality absent from build log',
        review=row['review']['status'])
def main():
    verify_sources()
    frozen=rows(Y/'REQUESTS_75.csv')
    baseline=rows(Y/'MAIN.csv')
    final=[];allbuild=[];summ=[];pools=[];states=[];rej=[];graph=[]
    for d in DATASETS:
        info=prior.locked(d+'/INPUT');i=info['input'];cap=i['meta']['cap_bytes'];batch=i['batch']
        orig=next(x for x in rows(Y/'BUILD_SUMMARY.csv') if x['dataset']==d)
        times=[]
        for j in range(1,6):
            z=prior.locked(d+f'/BUILD_{j}');seed=z['seed']
            assert seed==j+99
            rec={r['path']:r for r in z['rows']};p=rec['P'];n=rec['N'];f=rec['F']
            assert n['bytes']==cap
            trial=dict(dataset=d,seed=seed,uuid=z['uuid'],order=''.join(rec),
                       same_init=f['part']['initial']==p['part']['initial'])
            for k,v in rec.items():
                trial[k+'_s']=v['seconds'];trial[k+'_ready']=v['ready'];trial[k+'_labels']=v['labels']
                if k!='N':
                    for a in ('partition_s','train_time','pca_s','encoding_s'):trial[k+'_'+a]=v['part'][a]
                    trial[k+'_split']=v['s'];trial[k+'_review_s']=v['review']['seconds']
                    trial[k+'_V2_s']=v['log']['seconds']
            assert trial['same_init']
            if p['ready']:
                assert p['bytes']==sum(p['inventory'].values())==resident(i['meta'],p['s'])
                trial['P_N']=p['seconds']/n['seconds']
                if f['ready']:trial['P_F']=p['seconds']/f['seconds']
            else:rej.append(budgets(d,j,p,info))
            times.append(trial);allbuild.append(trial)
            st=d+f'/T{j}'
            plan=prior.locked(st+'_PLAN');paired_obs=observed(d,j)
            for a,_ in paired_obs.values():verify_slots(a,batch)
            grid={}
            for src in plan['files']:
                for v in prior.locked(d+'/'+src)['rows']:
                    verify_slots(v,batch);grid[key(v)]=v
            for v in plan['grid']:
                if v['origin'].startswith('control'):
                    k=next(a for a in prior.locked(d+'/DIAG')['Y']['control'] if key(v)==key(a))
                    verify_slots(k,batch);grid[key(k)]=k
                check(v['qps'],grid[key(v)]['qps'])
            assert len(grid)==plan['count']
            ref,obj,scores=winner(grid,i['targets'],cap*6//5)
            for s,pts in scores.items():
                pools.append(dict(dataset=d,seed=seed,shape=s,roles=[k for k,v in plan['shapes'].items() if tuple(v)==s],
                    best=pts,objective=obj.get(s),winner=s==ref,ties_best=ref is not None and obj.get(s)==obj[ref],
                    points=sum(k[0]==s for k in grid),bytes=next(v['bytes'] for k,v in grid.items() if k[0]==s)))
            if j==1:
                for v in grid.values():
                    if v['s']==p['s']:graph.append(dict(dataset=d,method='Ours',version='P8.5',phase='discovery',C=v['C'],R=v['R'],recall=v['recall'],qps=v['qps']))
            out=[]
            for req in plan['final']:
                g=req['target'];pt={k:unpack(v) for k,v in req['selected'].items()}
                assert pt['ref']==poolbest(grid,ref,g) and pt['P']==poolbest(grid,p['s'],g)
                sel=paired_obs.get(pt['P']);other=paired_obs.get(pt['ref']);base=paired_obs.get(pt.get('N'))
                item=dict(dataset=d,seed=seed,target=g,scope='full' if j==1 or plan['expanded'] else 'limited',
                    expanded=plan['expanded'],pool_n=len(grid),shapes=plan['shapes'],main_in_pool=bool(p['s']),
                    winner=ref,identical_path=bool(sel and pt['P']==pt['ref']),partition=p['state_hash'],labels=p['labels'],
                    tier=p['log']['tier'],shape=p['s'],bytes=p['bytes'],B0=cap,Bmax=6*cap//5,absolute=passes(sel,g),
                    discovery_P=pt['P'],discovery_ref=pt['ref'],discovery_ratio=req['ratio'],
                    **prefix(sel,'P'),**prefix(other,'ref'),**prefix(base,'N'))
                for name,b in [('ref',other),('N',base)]:
                    item.update({name+'_'+k:v for k,v in paired(sel,b,g).items()})
                item['joint']=bool(item.get('ref_ratio',0)>=.9 and p['bytes']<=item['Bmax'])
                ix=next(r for r in frozen if r['dataset']==d and int(r['seed'])==seed and float(r['target'])==g)
                for origrow in [ix]+([next(x for x in baseline if x['dataset']==d and float(x['target'])==g)] if j==1 else []):
                    for k in ('absolute','joint'):assert str(item[k])==origrow[k]
                    for k in ['P_qps','P_recall','ref_qps','ref_ratio','ref_lo','ref_hi','N_qps','N_ratio','N_lo','N_hi']:
                        if origrow.get(k):check(origrow[k],item[k])
                item['status']=ix['status'];final.append(item);out.append(item)
                if j==1:
                    for kk,m,v in [('N','individual',base),('P','Ours',sel)]:
                        if v:graph.append(dict(dataset=d,method=m,version='P8.5',phase='retest',target=g,**{k:v[0][k] for k in ('C','R','recall','qps')}))
            states.append(dict(dataset=d,seed=seed,scope=item['scope'],expanded=plan['expanded'],shape=p['s'],ready=p['ready'],
               labels=p['labels'],partition=p['state_hash'],tier=p['log']['tier'],review=p['review']['status'],bytes=p['bytes'],
               within_B0=p['bytes']<=cap if p['ready'] else None,within_max=p['bytes']<=cap*6//5 if p['ready'] else None,
               goals=len(out),absolute=sum(z['absolute'] for z in out),joint=sum(z['joint'] for z in out)))
        line=dict(dataset=d)
        for k in ['P_N','P_F','N','P','F']:
            vals=[v[k] for v in times if k in v] if '_' in k else [v[k+'_s'] for v in times if v[k+'_ready']]
            lo,hi=time_ci(vals)
            for a,b in dict(**dist(vals),lo=lo,hi=hi,pairs=len(vals)).items():
                line[k+'_'+a]=b;check(b,orig[k+'_'+a])
        line['saved_pct']=100*(1-line['P_N_median']);summ.append(line)
    table('MAIN',[x for x in final if x['seed']==100]);table('REQUESTS_75',final);table('INSTANCES_35',states)
    table('BUILD_PAIRS',allbuild);table('BUILD',summ);table('POOL',pools);table('REJECTIONS',rej)
    aux=rows(X/'AUX_GRID.csv')
    for v in rows(X/'GRID.csv'):
        if v['path']=='N':graph.append(dict(dataset=v['dataset'],version='P8',method='individual',phase='discovery',
            **{k:v[k] for k in ('C','R','recall','qps')}))
    for v in aux:
        name=v['method']
        if name=='pq':
            name+='16' if 'float16' in v['parameters'] else '32'
        graph.append(dict(dataset=v['dataset'],method=name,phase='appendix',parameters=v['parameters'],version=v['lineage'],recall=v['recall'],qps=v['qps']))
    table('ANN_POINTS',graph)
    assert len(rej)==7 and len(final)==75
    print('paired tables checked',len(final),'extensions',sum(r['expanded'] for r in states))
if __name__=='__main__':main()
