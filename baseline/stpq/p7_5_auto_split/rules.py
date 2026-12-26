"""Decision functions without test data or benchmark identifiers."""
from .common import *
def space(ev,i,pct,hw):
    a=np.maximum(ev,0.0);p=np.r_[0.,a.cumsum()];q=np.r_[0.,(a*a).cumsum()]
    if not p[-1] or not q[-1]:return {}
    out={}
    for s in shapes(len(ev)):
        h,m,t=s;sz=resident(i['meta'],s)
        if sz>i['meta']['cap_bytes']*pct//100:continue
        k,l=hw['coeff']['8/'+str(m)],hw['coeff']['4/'+str(t)]
        e=lambda v:k*(v[h+m]-v[h])+l*(v[-1]-v[h+m])
        out[s]=dict(s=s,bytes=sz,E1=p[h]/p[-1],E2=q[h]/q[-1],E=e(p),D=e(p)/p[-1],Dsq=e(q)/q[-1],bits=4+(12*h+4*m)/len(ev))
    return out
def window(space,eta,k):
    order=sorted(set(s[0] for s in space))
    if not order:return []
    h0=next((x['s'][0] for x in space.values() if x['E2']>=eta),order[-1])
    return sorted(order,key=lambda h:(abs(h-h0),h))[:k]
def pool(grid,eta,limit,k,route):
    used=window(grid,eta,k)
    keep=[]
    for h in used:
        rows=[a for s,a in grid.items() if s[0]==h]
        ok=[a for a in rows if a['D']<=limit]
        if route=='A':
            if rows[0]['E2']<eta or not ok:continue
            rows=ok
        if ok:keep.append(min(ok,key=lambda a:(a['bytes'],a['s']))['s'])
        keep.append(min(rows,key=lambda a:(a['D'],a['bytes'],a['s']))['s'])
    return sorted(set(keep))
def cost(i,hw,s,C,R,M,reuse,mode='gpu'):
    if mode=='traffic':return M*s[0]
    b=i['batch'];d=sum(s);h,m,t=s;l=i['L']
    x=[1,b*d*d/1e9,b*d*2000/1e9,b*C/1e6,b*M*h/1e9,b*M*l/1e9,b*C*l/1e6,b*R*math.log2(C)/1e6,b*R*m/1e9,b*R*t/1e9,b*M*h/1e9/max(1,reuse)]
    return max(float(np.dot(hw['weights'],x)),1e-10)
def synthetic(i,hw,s):
    return cost(i,hw,s,96,128,96*i['meta']['nonzero_n']/2000,i['batch']*96/2000)
def estimates(grid,chosen,trace,i,hw):
    layers=defaultdict(list)
    for row in trace['layers']:layers[row['h']].append(row)
    out=[]
    for s in chosen:
        e=grid[s]['E'];den=max(1e-30,math.sqrt(4*e/sum(s)))
        loss=sum(math.erfc(x/den) for x in trace['gaps'])/len(trace['gaps'])/20
        for a in layers[s[0]]:
            v=cost(i,hw,s,a['C'],a['R'],a['scans'],a['reuse'])
            out.append(dict(**a,s=s,bytes=grid[s]['bytes'],E=e,cost=v,pred=max(0.,a['S']-loss)))
    return out
def score(i,hw,rows,field='pred',interp='step',mode='gpu'):
    goals=i['targets'];best=defaultdict(dict);prev={}
    for x in sorted(rows,key=lambda x:(x['s'],x['R'],x['C'])):
        s=x['s'];r=x['R'];key=s,r;y=prev.get(key);prev[key]=x
        for g in goals:
            if x[field]<g:continue
            c=x['C'];m=x['scans']
            raw=x['cost'] if mode=='gpu' else s[0]*m
            cand=(raw,c,r)
            if interp!='step' and y and y[field]<g:
                u=(g-y[field])/(x[field]-y[field]);c=y['C']+u*(c-y['C'])
                m=(i['meta']['nonzero_n']/2000*c if interp=='C' else y['scans']+u*(m-y['scans']))
                v=cost(i,hw,s,c,r,m,y['reuse']+u*(x['reuse']-y['reuse']),mode)
                cand=min(cand,(v,c,r))
            best[s][g]=min(best[s].get(g,cand),cand)
    return normalize(best,goals)
def normalize(best,goals):
    lower={g:min((p[g][0] for p in best.values() if g in p),default=None) for g in goals}
    return {s:(max(p[g][0]/lower[g] for g in goals),[p[g] for g in goals]) for s,p in best.items() if len(p)==len(goals)}
def analytic(grid,i,hw,selected):
    return normalize({s:{g:(synthetic(i,hw,s),96,128) for g in i['targets']} for s in selected},i['targets'])
def choose(grid,i,scores,eps=0,policy='tolerance'):
    empty=dict(s=None,reason='no_common_shape',eligible=0)
    if not scores:return empty
    best=min(v[0] for v in scores.values());cap=i['meta']['cap_bytes']
    subset=list(scores)
    if policy in ['bits','equal','guard']:
        preferred=[s for s in scores if (grid[s]['bits']<=8 if policy=='bits' else grid[s]['bytes']<=cap)]
        if preferred and (policy!='guard' or min(scores[s][0] for s in preferred)<=best*(1+eps)):subset=preferred
    j=min(scores[s][0] for s in subset)
    good=[s for s in subset if scores[s][0]<=j*(1+(eps if policy=='tolerance' else 0))]
    order=sorted(good,key=lambda s:(grid[s]['bytes'],scores[s][0],s))
    s=order[0]
    vals=sorted(v[0] for v in scores.values())
    return dict(s=s,bytes=grid[s]['bytes'],bits=grid[s]['bits'],J=scores[s][0],Jstar=best,margin=vals[1]-vals[0] if len(vals)>1 else None,eligible=len(scores),proxy=scores[s][1])
def fixed(grid,i,hw,p):
    keep=pool(grid,p['eta'],p['limit'],8,'A')
    return choose(grid,i,analytic(grid,i,hw,keep),p['epsilon'])
def test():
    for s,b in [((96,32,128),9),((224,32,256),9.5)]:assert config(s)['average_bits']==b
    i=dict(targets=[.95],batch=1000,L=32,meta=dict(nonzero_n=1000000))
    x=[dict(s=(64,32,160),C=c,R=32,scans=c*500,reuse=1,cost=c*32000,pred=r) for c,r in [(4,.9),(8,.9),(16,1),(24,.88),(32,.95)]]
    assert abs(score(i,{},x,interp='M',mode='traffic')[(64,32,160)][1][0][1]-12)<1e-9
    assert score(i,{},x[:2],interp='C',mode='traffic')=={}
if __name__=='__main__':test()
