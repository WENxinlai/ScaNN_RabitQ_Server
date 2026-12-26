"""Frozen-pool diagnostics, never loaded by the selection or training processes."""
from .formal75 import *
from .rules import space,window
def ranks(a):
    _,rev,c=np.unique(a,return_inverse=True,return_counts=True)
    return (np.cumsum(c)-(c-1)/2)[rev]
def corr(a,b):
    if len(a)<2 or min(np.std(a),np.std(b))<1e-13:return None
    return np.corrcoef(a,b)[0,1]
def spectrum():
    raw=[];out=[];matches=[];counter=[];hw=lock75('PARAMETERS')
    for d in DATASETS:
        i=lock75(d+'/INPUT');ev=np.load(i['pca'])['eigenvalues'].astype(float)
        grid=space(ev,i,120,hw)
        for (s,c,r),x in getpool(d).items():
            if not s or (c,r)!=(64,128):continue
            raw.append(dict(dataset=d,**grid[s],h=s[0],m=s[1],survival=x['S']/x['U'],rmse=x['rmse'],loss=x['rerank_loss']))
    for feature,label in [('E1','survival'),('E2','survival'),('D','rmse'),('Dsq','rmse'),('D','loss'),('Dsq','loss')]:
        width=label=='survival'
        source=raw
        if width:
            groups=defaultdict(list)
            for r in raw:groups[r['dataset'],r['h']].append(r)
            source=[dict(rows[0],survival=np.mean([a[label] for a in rows])) for rows in groups.values()]
        for ds in DATASETS+['pooled']:
            sub=[r for r in source if ds=='pooled' or r['dataset']==ds]
            xs,ys=[np.array([v[k] for v in sub]) for k in (feature,label)]
            same=defaultdict(list)
            for r in sub:same[(r['dataset'],0 if width else r['h'])].append(r)
            pairs=[]
            for key,seq in same.items():
                a=sorted(seq,key=lambda r:r['h'] if width else r['m'])
                for u,v in zip(a,a[1:]):
                    z=(u[feature]-v[feature])*(u[label]-v[label])
                    if z:pairs.append(z>0)
                    if z<0 and ds!='pooled':
                        counter.append(dict(dataset=ds,feature=feature,label=label,first=u['s'],second=v['s'],x0=u[feature],x1=v[feature],y0=u[label],y1=v[label]))
            mae=None
            if ds!='pooled':
                train=[r for r in source if group(r['dataset'])!=group(ds)]
                w=np.sqrt([1/sum(group(a['dataset'])==group(r['dataset']) for a in train) for r in train])
                design=np.array([[1,v[feature]] for v in train])
                coef=np.linalg.lstsq(design*w[:,None],np.array([v[label] for v in train])*w,rcond=None)[0]
                mae=np.mean(abs(ys-(coef[0]+xs*coef[1])))
            out.append(dict(dataset=ds,feature=feature,label=label,n=len(xs),pearson=corr(xs,ys),spearman=corr(ranks(xs),ranks(ys)),adjacent=len(pairs),ordered=np.mean(pairs) if pairs else None,LODO_linear_MAE=mae))
    for name,rows in [('FEATURES',raw),('SPECTRAL_TEST',out),('COUNTEREXAMPLES',counter)]:csv_write(OUT/(name+'.csv'),rows)
def windows():
    proxies=table(OUT/'PROXY_ABLATIONS.csv')
    diagnostics=[];coverage=[];budget=[];hw=lock75('PARAMETERS')
    for ds in DATASETS:
        pool=getpool(ds);i=lock75(ds+'/INPUT');ev=np.load(i['pca'])['eigenvalues'].astype(float)
        fold=lock75('FOLDS')['folds'][group(ds)]
        for pct in (100,120):
            cap=i['meta']['cap_bytes']*pct//100;goals=i['targets']
            ref,upper,j=reference(pool,goals,cap)
            options=space(ev,i,pct,hw)
            eligible=set(k[0] for k,x in pool.items() if k[0] and x['bytes']<=cap)
            def relative(s):
                if s not in j:return None
                return min(pool[best(pool,s,g)]['qps']/pool[best(pool,ref,g)]['qps'] for g in goals)
            if ref:
                for cutoff in [.90,.95]:
                    ok=[s for s in j if relative(s)>=cutoff]
                    champion=min(ok,key=lambda s:(resident(i['meta'],s),s))
                    size=resident(i['meta'],champion)
                    budget.append(dict(dataset=ds,budget=pct,min_ratio=cutoff,s=champion,bytes=size,ret=relative(champion),over_cuvs_mib=(size-i['meta']['cap_bytes'])/2**20,saved_vs_ref_mib=(resident(i['meta'],ref)-size)/2**20))
            here=[x for x in proxies if x['dataset']==ds and int(x['budget'])==pct]
            for x in here:
                s=tuple(ast.literal_eval(x['s'])) if x['s'] else None
                status='REJECT' if not s else 'UNMEASURED' if s not in eligible else 'UNREACHABLE' if s not in j else 'OBSERVED'
                diagnostics.append(dict(**x,status=status,grid_ret=relative(s),qps=[pool[v]['qps'] if (v:=best(pool,s,g)) else None for g in goals] if s in eligible else None))
            for route in ('A','B'):
                for k in (1,2,3,5,8):
                    hs=window(options,fold[route]['eta'],k)
                    all0={s for s in options if s[0] in hs};tested=eligible&all0
                    vals=[relative(s) for s in tested if s in j]
                    def state(cutoff):
                        if vals and max(vals)>=cutoff:return 'YES'
                        return 'NO' if tested==all0 and ref else 'UNKNOWN'
                    chosen=next(a for a in reversed(diagnostics) if a['case']==f'{route}_window_{k}')
                    coverage.append(dict(dataset=ds,budget=pct,route=route,k=k,widths=hs,max_h=max(hs),reference=ref,hit_h=ref[0] in hs if ref else None,
                        eligible=len(all0),measured=len(tested),exists90=state(.9),exists95=state(.95),proxy_s=chosen['s'],proxy_grid_ret=chosen['grid_ret'],status=chosen['status']))
    for name,rows in [('WINDOWS',coverage),('ABLATION_STATUS',diagnostics),('MEMORY_FRONTIER',budget)]:csv_write(OUT/(name+'.csv'),rows)
def calibration():
    raw=[];stages=[]
    for d in DATASETS:
        trials=read(OUT/d/'CALIBRATION.json')
        for z in trials:
            if z['trial']==0:continue
            visits=z.get('visits',[])
            t=z.get('times',{}).copy()
            agg={k:sum(v.get(k,0) for v in visits) for k in ['route','project_scan','merge','model','replay','pairs','projected_rows','merges','n_replayed','encoded']}
            if z['method']=='p7':
                # Historical visits did not count replay shapes or rows.
                agg.update(n_replayed=None,encoded=None,merges=sum(sum(c<=v['maxC'] for c in TCS) for v in visits))
                maxh=max(s[0] for s in space(np.load(lock75(d+'/INPUT')['pca'])['eigenvalues'].astype(float),lock75(d+'/INPUT'),z['budget'],lock75('PARAMETERS')))
            else:
                maxh=max((v.get('h',0) for v in visits),default=0)
            raw.append(dict(dataset=d,budget=z['budget'],method=z['method'],trial=z['trial'],seconds=z['seconds'],torch_peak=z['torch_peak'],s=z['decision']['s'],exact=t.get('exact',0),visits=len(visits),max_h=maxh,**agg))
    for d,pct,m in itertools.product(DATASETS,[100,120],['A','B','full','p7']):
        sub=[r for r in raw if (r['dataset'],r['budget'],r['method'])==(d,pct,m)]
        row=dict(dataset=d,budget=pct,method=m)
        for k in ('seconds','exact','route','project_scan','merge','model','replay','pairs','projected_rows','merges','n_replayed','encoded','max_h','visits'):
            row[k]=np.median([r[k] for r in sub]) if all(r[k] is not None for r in sub) else None
        stages.append(row)
    csv_write(OUT/'CALIBRATION_TRIALS.csv',raw);csv_write(OUT/'CALIBRATION_SUMMARY.csv',stages)
if __name__=='__main__':
    calibration();spectrum();windows()
