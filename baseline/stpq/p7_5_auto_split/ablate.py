"""Read-only post-lock single-factor diagnostics using sealed base trajectories."""
from .rules import *
from .train import result
def diagnostics():
    lock75('SELECTOR_LOCK')
    hw=lock75('PARAMETERS');methods=[];candidates=[];smooth=[];cpu=[]
    for ds in DATASETS:
        i=lock75(ds+'/INPUT')
        settings=lock75('FOLDS')['folds'][group(ds)]
        archive=read(OUT/ds/'TRACE.json')
        default=next(v for v in archive['samples'] if v['n']==128 and v['seed']==100 and v['scheme']=='random')
        for pct in (100,120):
            grid=space(np.load(i['pca'])['eigenvalues'].astype(float),i,pct,hw)
            traces=result(grid,i,hw,default)
            valid=score(i,hw,estimates(grid,grid,archive['validation'],i,hw))
            def add(method,v,**kw):
                s=v['s'];qualities=valid.get(s)
                methods.append(dict(dataset=ds,budget=pct,case=method,s=s,bytes=grid[s]['bytes'] if s else None,J=v.get('J'),proxy_validation=min(t[0] for t in valid.values())/qualities[0] if qualities else None,**kw))
            first=sorted((x['bytes'],s) for s,x in grid.items() if x['E2']>=.95 and x['D']<=.001)
            add('analytic',dict(s=first[0][1] if first else None))
            for route in ('A','B'):
                params=settings[route];eta=params['eta'];dt=params['limit']
                def candidates_for(k):return pool(grid,eta,dt,k,route)
                def curves(lst):return [r for s in lst for r in traces[s]]
                def solve(k,mode='gpu',interp='step'):
                    kept=candidates_for(k)
                    if route=='A':return analytic(grid,i,hw,kept)
                    return score(i,hw,curves(kept),mode=mode,interp=interp)
                for k in (1,2,3,5,8):
                    v=choose(grid,i,solve(k),params['epsilon'])
                    add(route+'_window_'+str(k),v,widths=window(grid,eta,k))
                sc=solve(8)
                for policy in ('bits','equal','tolerance','guard'):
                    for eps in (EPS if policy in ('guard','tolerance') else [0]):
                        add(f'{route}_{policy}_{eps}',choose(grid,i,sc,eps,policy))
                if route=='B':
                    shortlist=candidates_for(3)
                    for mode in ('gpu','traffic'):
                        for variant in ('step','C','M'):
                            add(f'{mode}_{variant}',choose(grid,i,solve(3,mode,variant),params['epsilon']))
                    for tr in archive['samples']:
                        z=estimates(grid,shortlist,tr,i,hw)
                        dec=choose(grid,i,score(i,hw,z),params['epsilon'])
                        add(f"sample_{tr['scheme']}_{tr['n']}_{tr['seed']}",dec,sample_s=tr['sampling'],overlap_256=tr['overlap_256'],gt_s=tr['exact'])
                    for s in shortlist:
                        for r in i['R']:
                            chain=sorted((x for x in traces[s] if x['R']==r),key=lambda x:x['C'])
                            for a,b,c in zip(chain,chain[1:],chain[2:]):
                                if c['pred']>a['pred']:
                                    for unit in ['C','scans']:
                                        w=(b[unit]-a[unit])/max(c[unit]-a[unit],1e-30)
                                        smooth.append(dict(dataset=ds,budget=pct,s=s,R=r,unit=unit,mid=b['C'],observed=b['pred'],estimated=a['pred']+(c['pred']-a['pred'])*w))
                kept=set(candidates_for(8));domains=set(window(grid,eta,3))
                for s in shapes(i['meta']['d']):
                    reason='above_cap' if s not in grid else 'kept' if s in kept else 'E2' if route=='A' and grid[s]['E2']<eta else 'distortion' if grid[s]['D']>dt else 'interior'
                    candidates.append(dict(dataset=ds,budget=pct,route=route,s=s,reason=reason,in3=s[0] in domains,**{k:v for k,v in grid.get(s,{}).items() if k!='s'}))
            groups=defaultdict(list)
            for s,observations in traces.items():
                for r in observations:groups[s,r['R']].append(r['pred'])
            diff=np.concatenate([np.diff(a) for a in groups.values()])
            cpu.append(dict(dataset=ds,budget=pct,adjacent=len(diff),flat=int((diff==0).sum()),decreasing=int((diff<0).sum())))
    for file,vals in [('PROXY_ABLATIONS',methods),('CANDIDATES',candidates),('INTERPOLATION',smooth),('MONOTONICITY',cpu)]:
        csv_write(OUT/(file+'.csv'),vals)
if __name__=='__main__':diagnostics()
