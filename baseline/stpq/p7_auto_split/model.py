"""No dataset identifier, archive or test-data input."""
from .probe import *
from .micro import features
import math
def options(c,cap,hw):
    ev=np.r_[0,np.cumsum(c.ev)]
    out={}
    for s in shapes(c.d):
        h,m,t=s
        if resident(c.meta,s)>cap:continue
        e=sum(hw['coeff'][str(b)+'/'+str(n)]*(ev[j+n]-ev[j]) for j,n,b in [(h,m,8),(h+m,t,4)])
        out[s]=float(max(0,e))
    return out
def minimize(rows,goals,key='cost',field='pred'):
    best={}
    for x in rows:
        for g in goals:
            if x[field]<g:continue
            a=best.setdefault(x['s'],{})
            if g not in a or (x[key],x['C'],x['R'])<(a[g][key],a[g]['C'],a[g]['R']):a[g]=x
    bounds={g:min((d[g][key] for d in best.values() if g in d),default=None) for g in goals}
    choices=[]
    for s,pts in best.items():
        if len(pts)==len(goals):
            choices.append((max(x[key]/bounds[g] for g,x in pts.items()),next(iter(pts.values()))['bytes'],s))
    if not choices:return dict(s=None,reason='no_common_index',bounds=bounds,points=[])
    factor,_,s=min(choices)
    return dict(s=s,factor=factor,bounds=bounds,points=[dict(target=g,**best[s][g]) for g in goals])
def rank(c,rows,goals):
    selected=[];why=[]
    for g in goals:
        ok=[x for x in rows if x['S']>=g]
        if not ok:continue
        def add(x,reason):
            if x['s'] not in selected:selected.append(x['s'])
            why.append([g,reason,x['s']])
        x=min(ok,key=lambda x:(x['pred']<g,x['cost'],x['bytes'],x['s'],x['C'],x['R']))
        add(x,'fast')
        add(min(ok,key=lambda x:(-x['pred'],x['cost'],x['bytes'],x['s'])),'margin')
        lower=[y for y in ok if y['bytes']<x['bytes'] and y['s'] not in selected]
        if lower:add(min(lower,key=lambda y:(y['pred']<g,-y['bytes'],y['cost'],-y['pred'],y['s'])),'shorter')
    return selected,why
def merge(s,rows,orig,r):
    if rows.numel()>16000000 and len(rows)>1:
        parts=[merge(x,y,orig,r) for x,y in zip(s.chunk(2),rows.chunk(2))]
        return tuple(torch.cat(x) for x in zip(*parts))
    ids=orig[rows.clamp_min(0).long()]
    bits=s.contiguous().view(torch.int32).long()
    high=torch.where(bits<0,bits^0x7fffffff,bits)
    keys=(high<<32)|(0xffffffff-ids)
    keys.masked_fill_(rows<0,torch.iinfo(torch.long).min)
    at=keys.topk(r,dim=-1).indices
    return ids.gather(-1,at).masked_fill(rows.gather(-1,at)<0,-1),s.gather(-1,at)
def prefix(c,ids,q,gt,maxc,h):
    i=c.inp;l=i['L'];n=len(ids);times={}
    t=sync_time()
    cl,ip=old.route(c.c,c.c.square().sum(1),q,maxc)
    times['route']=sync_time()-t;t=sync_time()
    sc,rr,k=local(c,q,ids,cl,ip,h)
    times['project_scan']=sync_time()-t;t=sync_time()
    rank=torch.full((n,2000),2000,device='cuda',dtype=torch.long)
    rank.scatter_(1,cl,torch.arange(maxc,device='cuda')[None,:].expand(n,-1))
    gr=rank.gather(1,c.labels[gt])
    pos=gr.clamp_max(maxc-1)[:,:,None]*l+torch.arange(l,device='cuda')
    ar=rr.gather(-1,pos.flatten(1)[None].expand(len(rr),-1,-1)).view(len(rr),n,10,l)
    hits=(c.originals[ar.clamp_min(0).long()]==gt[None,:,:,None])&(ar>=0)
    keep=hits.any(-1)
    db=c.offsets.diff()[cl].long().cumsum(1)
    layers={};data={};checks=[]
    for tc in i['C']:
        if tc>maxc:break
        routed=gr<tc
        a=(keep&routed[None]).sum((1,2))
        rmax=min(max(i['R']),tc*l)
        ci,sv=merge(sc[:,:,:tc*l],rr[:,:,:tc*l],c.originals,rmax)
        matches=(ci[:,:,:,None]==gt[None,:,None,:]).any(-1).cumsum(-1)
        counts=matches.sum(1).cpu().numpy()
        uniq=cl[:,:tc].flatten().bincount(minlength=2000)
        reuse=float((uniq.float()**2).sum()/uniq.sum())*i['batch']/n
        work=float(db[:,tc-1].double().mean())
        route=float(routed.sum())/(n*10)
        a=a.cpu().numpy()/(n*10)
        for j in range(len(sc)):
            width=(j+1)*32
            data[width,tc]=(ci[j],sv[j])
            for r in i['R']:
                if r>rmax:continue
                s=float(counts[j,r-1])/(n*10)
                assert s<=a[j]<=route
                layers[width,tc,r]=dict(U=route,A=a[j],S=s,scans=work,reuse=reuse,active=int((uniq>0).sum()) if j==0 else None)
    times['merge']=sync_time()-t
    return layers,data,dict(**times,projected_rows=k[-1],pairs=int(db[:,-1].sum()))
def predict(c,opt,layers,gaps,hw):
    i=c.inp;rows=[]
    byh={}
    for (h,tc,r),z in layers.items():byh.setdefault(h,[]).append((tc,r,z))
    for s,e in opt.items():
        sigma=math.sqrt(2*e/c.d)
        loss=sum(math.erfc(t/max(1e-30,sigma*math.sqrt(2))) for t in gaps)/len(gaps)/20
        for tc,r,z in byh[s[0]]:
            x=features(s,i['batch'],c.d,tc,r,i['L'],z['scans'],z['reuse'])
            cost=max(1e-10,float(np.dot(x,hw['weights'])))
            rows.append(dict(s=s,C=tc,R=r,E=e,cost=cost,traffic=s[0]*z['scans'],bytes=resident(c.meta,s),pred=max(0,z['S']-loss),**z))
    return rows
def replay(c,q,gt,data,rows,selected):
    result=[]
    for s in selected:
        choices=[x for x in rows if x['s']==s]
        flat=[data[s[0],tc][0] for tc in sorted({x['C'] for x in choices})]
        union=torch.cat(flat,1).flatten().unique()
        union=union[union>=0]
        if not len(union):continue
        idx=encode(c,s,union)
        qr=q@idx['p']
        for x in choices:
            r=x['R'];ci,sv=data[s[0],x['C']]
            sub=ci[:,:r].contiguous()
            pos=torch.searchsorted(union,sub).int().masked_fill_(sub<0,-1)
            ids,_,_,_,_=api.extension('fp16').fused(sv[:,:r].contiguous(),pos,idx['mid'],idx['far'],idx['scale_mid'],idx['scale_far'],qr,idx['head'],idx['beta_head'],idx['beta_aux'],idx['originals'],c.inp['L'],r,c.inp['mode'],False)
            final=float((ids[:,:,None]==gt[:,None,:]).any(1).sum())/gt.numel()
            assert final<=x['S']
            result.append(dict(**x,F=final,n_encoded=len(union)))
    return result
def select(c,pct,hw,n=256,seed=100,ids=None,pool=None,forced=None):
    start=sync_time();times={};i=c.inp;cap=c.meta['cap_bytes']*pct//100
    if ids is None:ids=old.samples(c,n,seed)
    q=c.x[ids]
    opt=options(c,cap,hw);goals=i['targets']
    times['sample_grid']=sync_time()-start;t=sync_time()
    if pool is not None:
        oldctx=c;lookup=torch.full((c.n,),-1,dtype=torch.long,device='cuda');lookup[pool]=torch.arange(len(pool),device='cuda')
        c=init(Context(c.x[pool],c.c,c.labels[pool],c.p),i)
        c.ev=oldctx.ev;ids=lookup[ids]
        c.sorted_inverse=torch.cat([c.sorted_inverse,torch.tensor([-1],device='cuda')])
        c.inverse=torch.cat([c.inverse,torch.tensor([-1],device='cuda')])
    vals,gt=dense(c,q,ids)
    gaps=(vals[:,9]-vals[:,10]).cpu().tolist();gt=gt[:,:10]
    times['exact']=sync_time()-t
    h=max(s[0] for s in opt);previous=[];selected=[];why=[]
    for maxc in (256,512,1024,2000):
        layers,data,tm=prefix(c,ids,q,gt,maxc,h)
        t=sync_time();rows=predict(c,opt,layers,gaps,hw)
        if not previous:
            selected,why=rank(c,rows,goals)
            if forced is not None:selected=forced
        elif not selected and forced is None:selected,why=rank(c,rows,goals)
        tm['model']=sync_time()-t;t=sync_time()
        act=replay(c,q,gt,data,rows,selected)
        joint=minimize(act,goals,field='F')
        tm['replay']=sync_time()-t
        previous.append(dict(maxC=maxc,**tm))
        del data
        if joint['s'] or forced is not None:break
    ablations=dict(traffic=minimize(rows,goals,'traffic'),gpu=minimize(rows,goals),spectral=min(opt,key=lambda x:(opt[x],x)),joint=joint)
    summary=dict(n=n,seed=seed,budget=pct,seconds=sync_time()-start,peak=torch.cuda.max_memory_allocated(),times=times,visits=previous,selected=selected,why=why,**ablations)
    return summary,act,rows,(gt if pool is None else pool[gt])
