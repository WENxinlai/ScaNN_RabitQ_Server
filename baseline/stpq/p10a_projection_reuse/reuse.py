"""P10-A internal adapters. Preserve all model, replay and CUDA primitives."""
from .common import *
from baseline.stpq.p9_5_single_budget import build as archive
from baseline.stpq.p7_6_budget import prefix
from baseline.stpq.p7_auto_split import engine
from types import FunctionType
from functools import lru_cache
import inspect,copy
w=archive.w
a=w.a
torch=w.torch
v=engine.v
digest=archive.digest

def setup(d,base_only=True):
    init()
    uid=w.check()
    if done(d+'/GPU'):assert uid==locked(d+'/GPU')['uid']
    else:seal(d+'/GPU',dict(uid=uid))
    a.prepare();w.trainer.extension()
    raw,params,hw=ref.cfg(d)
    i=ref.clean(raw)
    if base_only:
        allowed={Path(raw[k]).resolve() for k in ['base','base_ids'] if k in raw}
        def guard(event,args):
            if event!='open' or not isinstance(args[0],(str,bytes)) or not str(args[1]).startswith('r'):return
            p=Path(os.fsdecode(args[0])).resolve()
            if p.suffix in ('.npy','.npz','.pt','.bin','.fvecs'):
                if p not in allowed and not (p.parent==ref.CACHE/d and p.name in [f'P_{j}.npz' for j in range(1,6)]):
                    raise PermissionError(p)
        sys.addaudithook(guard)
    x,_=archive.stream.stream(d,raw,False)
    return x,i,params,hw

def snapshot(d,j,x,i):
    r=ref.locked(f'{d}/P_{j}');p=ref.CACHE/d/r['state']
    assert sha(p)==r['state_hash']
    c=archive.ctx(x,i,p)
    assert all(r[k]==h for k,h in archive.identity(c).items())
    return c

def release():
    gc.collect();torch.cuda.empty_cache();w.check()

def stamp(events,name):
    if events is not None:
        e=torch.cuda.Event(enable_timing=True);e.record();events.append((name,e))
def durations(events):
    t={}
    for (_,x),(name,y) in zip(events,events[1:]):
        t[name]=t.get(name,0.)+x.elapsed_time(y)
    return t

def extend(z,cl,h):
    c=z.c;n=len(c.originals);method=z.method
    events=[] if z.profile else None
    stamp(events,'start')
    old_h=getattr(z,'current',0)
    if old_h==h:
        # Preserve the reference's rerouting and partial-tail GEMM on C expansion.
        z.tiles=[]
        pr=prefix.extend(z,cl,h)
        z.work.append(dict(h=h,ranges=pr,hit=0,projected=sum(r[2] for r in pr),kind='unchanged width'))
        return pr
    if old_h:
        z.local.clear();z.layers.clear();z.merged.clear()
    z.current=h
    active=torch.zeros(2000,device='cuda',dtype=torch.bool)
    active[cl.flatten()]=True
    need=active[c.labels[c.originals]]
    same=bool(old_h and z.tiles and torch.equal(need,z.valid))
    if not same:
        z.tiles=[]
        z.rows=torch.where(need)[0]
    rows=z.rows
    stamp(events,'row_selection')
    z.valid=need
    z.head=torch.empty(n,h,dtype=torch.half,device='cuda')
    z.beta=torch.empty(h//32,n,dtype=torch.half,device='cuda')
    stamp(events,'allocation')
    col=c.p[:,:h]
    cp=c.c@col
    stamp(events,'center_gemm')
    limit=z.max_h
    use_max=method=='maximum' or (method=='adaptive' and old_h>0)
    end=limit if use_max else h
    hits=0;calls=0;columns=0;diff=0;dhalf=0;peakdiff=0.;rawhash=[]
    next_tiles=[]
    for j,rr in enumerate(rows.split(32768)):
        rec=z.tiles[j] if same else None
        res=proj=None
        if rec is None:
            ids=c.originals[rr];lab=c.labels[ids]
        else:
            ids,lab,res,cr,proj=rec
        stamp(events,'indices')
        if res is None:
            center=c.c[lab];x=c.x[ids]
            stamp(events,'gather')
            res=x-center
            del x
            stamp(events,'residual')
            if rec is None:cr=(center*res).sum(1)
            del center
        else:hits+=len(rr)
        stamp(events,'cross')
        if proj is None:
            raw=res@c.p[:,:end];calls+=1;columns+=len(rr)*end
        elif proj.shape[1]>=h:
            raw=proj
        else:
            lo=proj.shape[1]
            raw=torch.cat((proj,res@c.p[:,lo:end]),1)
            calls+=1;columns+=len(rr)*(end-lo)
        stamp(events,'base_gemm')
        hd=raw[:,:h].half()
        stamp(events,'fp16')
        if z.audit and method in ('maximum','increment','adaptive'):
            expected=res@col
            bad=(raw[:,:h].view(torch.int32)!=expected.view(torch.int32))
            diff+=int(bad.sum());dhalf+=int((hd.view(torch.int16)!=expected.half().view(torch.int16)).sum())
            peakdiff=max(peakdiff,float((raw[:,:h]-expected).abs().max()))
            del bad,expected
        z.head[rr]=hd
        stamp(events,'head_write')
        block=(cp[lab]*hd.float()).reshape(len(rr),-1,32).sum(2).cumsum(1)
        b=(cr[:,None]-block).T.half()
        stamp(events,'beta')
        z.beta[:,rr]=b
        stamp(events,'beta_write')
        if method!='instrument' and h<limit:
            save_res=method=='full' or (method=='bounded' and j<8)
            save_proj=method in ('maximum','increment','adaptive')
            next_tiles.append((ids,lab,res if save_res else None,cr,raw if save_proj else None))
        del raw,res,cr,hd,block,b
    z.tiles=next_tiles
    stamp(events,'release')
    stat=dict(h=h,rows=len(rows),hit=hits,calls=calls,row_cols=columns,fp32_diff=diff,
              fp16_diff=dhalf,max_abs=peakdiff,projected=end,kind=method)
    if events:z.events.append(events)
    z.work.append(stat)
    return [[0,h,len(rows)]]

# Keep the historical scan body and only bind a private projection function.
scan=FunctionType(prefix.incremental.__code__,dict(vars(prefix),extend=extend))

def evidence(z,cl,h):
    # Hash only valid rows. Unprobed rows in P9.5 use uninitialized storage.
    out=[]
    for rr in torch.where(z.valid)[0].split(32768):
        out.append((digest(rr),digest(z.head[rr]),digest(z.beta[:,rr])))
    return hashobj(out)

@lru_cache(None)
def selector_impl():
    src=inspect.getsource(smq.select)
    line='from baseline.stpq.p7_6_budget import selector as kernel'
    call='z=kernel.Request(c,hw,params,2,detail)'
    assert src.count(call)==1 and src.count(line)==1
    env=dict(vars(smq),kernel=w.selector)
    exec(src.replace(line,'').replace('detail=False):','detail=False,request=None):').replace(call,'z=request'),env)
    return env['select']

def select(c,fold,hw,method='A0',audit=False,profile=False):
    if method=='A0' and not audit and not profile:
        return smq.select(c,8,fold=fold,hw=hw)
    impl=selector_impl()
    start=sync_time()
    traces=[]
    class Request(w.selector.Request):
        def scan(self,h,limit):
            fn=prefix.incremental if method=='A0' else scan
            layers,data,t=fn(self,h,limit)
            if audit:
                traces.append(dict(projection=evidence(self,None,h),layers=hashobj(list(layers.items())),
                    candidates=hashobj([(k,digest(x),digest(y)) for k,(x,y) in data.items()])))
            return layers,data,t
    z=Request(c,hw,fold,2,audit)
    z.method=method;z.profile=profile;z.audit=audit;z.events=[];z.work=[]
    z.max_h=max(x[0] for x in smq.legal(c.d,8))
    log=impl(c,8,hw=hw,fold=fold,detail=audit,request=z)
    log['work']=z.work
    if audit:log['traces']=traces
    if profile:log['events']=[durations(e) for e in z.events]
    del z
    log['seconds']=sync_time()-start
    return log

def context(c,s):
    q=copy.copy(c);q.layout=2;q.shape=tuple(s);q.inv=None
    return q,engine.stpq.parameters(q,engine.config(s))

def project_all(c,cols,cr):
    # One 16384-row input tile for all three projections, no N x D residual.
    out=[torch.empty(len(cr),col.shape[1],device='cuda') for col in cols]
    for st in range(0,len(cr),16384):
        sl=slice(st,st+16384)
        ids=c.mapping[sl];center=c.c[c.lenc[sl]]
        r=c.x[ids]-center
        cr[sl]=(center*r).sum(1)
        for x,p in zip(out,cols):
            torch.mm(r,p,out=x[sl])
        del center,r
    return out

@lru_cache(None)
def shared_encoder():
    # Retain the complete V5G path including flags, checks, beta and hashing.
    src=inspect.getsource(v.encode)
    ix=src.index("    with stage(rec,'bias_original_cross_term')")
    end=src.index('    for j,(name,b,col)',ix)
    src=src[:ix]+'    shared=project_all(c,cols,cr)\n'+src[end:]
    assert src.count('raw=project(c,col)')==1
    src=src.replace('raw=project(c,col)','raw=shared.pop(0)')
    env=dict(vars(v),project_all=project_all)
    exec(src,env)
    return env['encode']

def encode(c,s,opt):
    if not opt:return a.encode(c,s)
    q,cols=context(c,s)
    o=shared_encoder()(q,cols,'V5G',True)
    idx=v.layout(q,'V5G',o,cols)
    idx['backend']='packed'
    assert sum(a.inventory(idx).values())==smq.resident(c.meta,s)
    return idx
