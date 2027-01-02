"""Evaluate P7.5, never fit on real measurements or modify selector locks."""
from .core import *
from ast import literal_eval
from itertools import combinations

def summarize(data,budget,d,g,scope):
    out=[]
    for model in MODELS:
        y=np.array([x['seconds'] for x in data])
        t=np.array([x[model] for x in data])
        ape=100*abs(t/y-1)
        z=dict(dataset=d,budget=budget,target=g,scope=scope,model=model,n=len(y),
               median_APE_pct=np.median(ape),p90_APE_pct=np.percentile(ape,90),rho=rho(t,y))
        if g:
            j=min(range(len(y)),key=lambda j:(t[j],data[j]['s'],data[j]['C'],data[j]['R']))
            z.update(winner_retention=y.min()/y[j],selected=data[j]['s'],C=data[j]['C'],R=data[j]['R'])
        if d!='pooled':
            close=[float(a*b>0)+0.5*float(b==0) for i,j in combinations(range(len(y)),2)
                   if y[i]!=y[j] and max(y[i],y[j])<=1.10*min(y[i],y[j])
                   for a,b in [(y[i]-y[j],t[i]-t[j])]]
            z.update(close_pairs=len(close),close_accuracy=np.mean(close) if close else None)
        out.append(z)
    return out

def run():
    locked('DECISIONS')
    models=locked('MODELS')
    data=[];out=[]
    for d in DS:
        i=read(H/d/'INPUT.json')
        tr=next(z for z in read(H/d/'TRACE.json')['samples'] if z['scheme']=='random' and z['seed']==100 and z['n']==128)
        lookup={(r['h'],r['C'],r['R']):r for r in tr['layers']}
        for r in rows(H/'PREDICTION_CHECK.csv'):
            if r['dataset']!=d:continue
            s=literal_eval(r['s']);C=int(r['C']);R=int(r['R'])
            t=lookup[s[0],C,R]
            x=features(s,i['batch'],C,R,i['L'],t['scans'],t['reuse'])
            pred={k:predict(x,m) for k,m in models.items()}
            assert pred['CM-11']==float(r['estimated']) and t['scans']*s[0]==float(r['traffic'])
            data.append(dict(dataset=d,budget=int(r['budget']),s=s,C=C,R=R,L=i['L'],
                             seconds=float(r['measured']),recall=float(r['recall']),**pred))
    for b in [100,120]:
        allrows=[r for r in data if r['budget']==b]
        out+=summarize(allrows,b,'pooled',None,'all')
        for d in DS:
            z=[r for r in allrows if r['dataset']==d]
            assert len({(x['s'],x['C'],x['R']) for x in z})==len(z)
            out+=summarize(z,b,d,None,'all')
            for g in GOALS[d]:
                a=[r for r in z if r['recall']>=g]
                if not a:continue
                out+=summarize(a,b,d,g,'true_feasible')
                best=min(r['seconds'] for r in a)
                out+=summarize([r for r in a if r['seconds']<=1.10*best],b,d,g,'within10pct')
    pts=defaultdict(list)
    for r in rows(H/'RANK_POINTS.csv'):
        pts[tuple(list(r.values())[:5])].append((float(r['predicted_cost']),float(r['real_seconds']),literal_eval(r['s'])))
    checks=[]
    for r in rows(H/'COST_RANK.csv'):
        vals=pts.pop(tuple(list(r.values())[:5]))
        x,y,s=zip(*vals)
        value=min(y)/min(vals,key=lambda t:(t[0],t[2]))[1]
        assert value==float(r['winner_ret']) and len(y)==int(r['n'])
        corr=rho(x,y)
        checks.append(dict(**r,rho_recomputed=corr,retention_recomputed=value,
                           rho_matches=(abs(float(r['spearman'])-corr)<1e-12 if r['spearman'] and corr is not None else not r['spearman'] and corr is None)))
    assert not pts
    write('HISTORICAL_POINTS',data);write('RANK_AUDIT',checks);write('MODEL_COMPARISON',out)
    print('rank groups',len(checks),'matching',sum(r['rho_matches'] for r in checks))
    for z in out:
        if z['budget']==100 and z['scope']=='all':print(z)
if __name__=='__main__':run()
