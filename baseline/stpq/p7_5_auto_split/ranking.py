"""Offline score checks after both selection locks, no parameters returned to selectors."""
from .insights import *
from .rules import estimates,score
def run():
    output=[];rows=[];rw=[];shifts=[]
    params=lock75('PARAMETERS')
    lock75('SELECTOR_LOCK')
    for d in DATASETS:
        info=lock75(d+'/INPUT')
        traces=read(OUT/d/'TRACE.json')
        z=next(row for row in traces['samples'] if row['scheme']=='random' and row['n']==128 and row['seed']==100)
        ev=np.load(info['pca'])['eigenvalues'].astype(float)
        old=read(OUT/d/'DECISIONS.json')
        observed=getpool(d)
        for b in (100,120):
            space0=space(ev,info,b,params)
            obs=sorted(set(s for s,c,r in observed if s in space0))
            predictions=estimates(space0,obs,z,info,params)
            for r in predictions:
                x=observed[r['s'],r['C'],r['R']]
                output.append(dict(dataset=d,budget=b,s=r['s'],C=x['C'],R=x['R'],estimated=r['cost'],traffic=r['scans']*r['s'][0],
                                   measured=x['median'],recall=x['recall'],pred=r['pred'],pred_S=r['S'],S=x['S'],pred_loss=r['S']-r['pred'],loss=x['rerank_loss']))
            for name in ('traffic','gpu'):
                for interp in ('step','C','M'):
                    costs=score(info,params,predictions,interp=interp,mode=name)
                    for ix,g in enumerate(info['targets']):
                        vals=[]
                        for s,(j,ps) in costs.items():
                            feasible=[x for (a,c,r),x in observed.items() if s==a and c<=256 and x['recall']>=g]
                            if not feasible:continue
                            best=min(feasible,key=lambda x:x['median'])
                            v,c,r=ps[ix]
                            vals.append((v,best['median'],s))
                            rows.append(dict(dataset=d,budget=b,policy=name,interpolation=interp,target=g,s=s,predicted_cost=v,
                                             real_seconds=best['median'],predicted_C=c,predicted_R=r,best_C=best['C'],best_R=best['R']))
                        if not vals:continue
                        x,y=zip(*[(a,b) for a,b,s in vals])
                        rw.append(dict(dataset=d,budget=b,policy=name,interpolation=interp,target=g,n=len(x),
                            spearman=corr(ranks(x),ranks(y)),winner_ret=min(y)/min(vals,key=lambda r:(r[0],r[2]))[1]))
            for kind in ['A','B']:
                choice=old['choices'][str(b)][kind]['s']
                if not choice:continue
                s=tuple(choice)
                x=space0[s]
                adj=[u for u in space0 if u[0]==s[0] and u[1]!=s[1]]
                # Relative RMS of FP16 head truncation from disjoint, synthetic normal input.
                rr=np.random.default_rng(100).standard_normal((4096,s[0])).astype('f4')
                a=(rr-rr.astype('f2').astype('f4')).astype('f8')
                fp=float((a*a).sum()/(rr*rr).sum())*x['E1']
                shifts.append(dict(dataset=d,budget=b,method=kind,s=s,normalized_distortion=x['D'],head_proxy=fp,
                                   relative_fp16=fp/x['D'],alternatives_same_width=len(adj)))
    for f,data in [('PREDICTION_CHECK',output),('RANK_POINTS',rows),('COST_RANK',rw),('HEAD_ROUNDING',shifts)]:
        csv_write(OUT/(f+'.csv'),data)
if __name__=='__main__':run()
