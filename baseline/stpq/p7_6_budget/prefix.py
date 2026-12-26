"""Exact expansion within one live request. Evict local scores if route ties reorder."""
from .gpu import *
from baseline.stpq.p7_auto_split.model import merge
from baseline.stpq.p7_auto_split.engine import v

def extend(z,cl,h):
    c=z.c;n=len(c.originals)
    if not hasattr(z,'head'):
        z.valid=torch.zeros(n,device='cuda',dtype=torch.bool)
        z.head=torch.empty((n,0),device='cuda',dtype=torch.half)
        z.beta=torch.empty((0,n),device='cuda',dtype=torch.half)
    before=z.head.shape[1]
    if before and h!=before:
        # GEMM output width changes cuBLAS rounding. Invalidate dependent tensors.
        z.local.clear();z.layers.clear();z.merged.clear()
        z.valid.zero_();before=0
    if not before:
        z.head=z.head.new_empty(n,h)
        z.beta=z.beta.new_empty(h//32,n)
    active=torch.zeros(2000,device='cuda',dtype=torch.bool)
    active[cl.flatten()]=True
    need=active[c.labels[c.originals]]
    if before:
        if torch.equal(need,z.valid):return []
        # Match the 32768-row reference GEMM geometry. Only groups whose
        # membership changes are reprojected. Recheck previously routed rows.
        rows=torch.where(need)[0]
        oldrows=torch.where(z.valid)[0]
        prefix=min(len(rows),len(oldrows))
        where=torch.where(rows[:prefix]!=oldrows[:prefix])[0]
        start=(int(where[0]) if len(where) else prefix)//32768*32768
        update=rows[start:]
        stale=update[z.valid[update]]
        was=z.head[stale];wb=z.beta[:,stale]
    else:
        update=torch.where(need)[0]
    counts=[[0,h,len(update)]]
    cp=c.c@c.p[:,:h]
    for rr in update.split(32768):
        if not len(rr):continue
        ids=c.originals[rr];lab=c.labels[ids];center=c.c[lab];x=c.x[ids]-center
        hd=(x@c.p[:,:h]).half()
        z.head[rr]=hd
        cr=(center*x).sum(1)
        block=(cp[lab]*hd.float()).reshape(len(ids),-1,32).sum(2).cumsum(1)
        z.beta[:,rr]=(cr[:,None]-block).T.half()
    if before and (not torch.equal(was,z.head[stale]) or not torch.equal(wb,z.beta[:,stale])):
        z.local.clear();z.layers.clear();z.merged.clear()
    z.valid=need
    return counts

def incremental(z,h,maxc):
    c=z.c;ids=z.ids;q=z.q;gt=z.gt;i=c.inp;l=i['L'];n=len(q)
    t=sync_time()
    if not hasattr(z,'ip'):
        z.ip=q@c.c.T;z.route_score=2*z.ip-c.c.square().sum(1)
        z.local={};z.merged={};z.layers={};z.ex=c.sorted_inverse[c.inverse[ids]].int()
    cl=z.route_score.topk(maxc,1,sorted=True).indices
    ip=z.ip.gather(1,cl)
    widths=z.widths
    t1=sync_time();pr=extend(z,cl,h)
    t2=sync_time();qh=(q@c.p[:,:h]).half()
    scans=[];acc=[];route_resets=0
    for w in widths:
        off=0
        if w in z.local:
            oldcl,ss,rr=z.local[w];k=min(oldcl.shape[1],maxc)
            if torch.equal(cl[:,:k],oldcl[:,:k]):off=k
            else:
                route_resets+=1
                z.merged={key:val for key,val in z.merged.items() if key[0]!=w}
        if off<maxc:
            qi,ra,ptr,_,cs=old.prepare(cl[:,off:].int().contiguous(),ip[:,off:].contiguous(),len(c.c))
            a,b=api.extension('fp16').stage1(z.head[:,:w].contiguous(),qh[:,:w].contiguous(),
                    c.offsets,qi,ra,ptr,cs,z.beta[w//32-1],maxc-off,l,True,z.ex)
            ss,rr=(torch.cat((ss,a),1),torch.cat((rr,b),1)) if off else (a,b)
            z.local[w]=(cl,ss,rr)
            scans.append([w,off,maxc])
        acc.append((ss[:,:maxc*l],rr[:,:maxc*l]))
    sc,rr=[torch.stack(x) for x in zip(*acc)]
    t3=sync_time()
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
        if all((w,tc) in z.merged for w in widths):
            for w in widths:
                data[w,tc]=z.merged[w,tc]
                for r in i["R"]:
                    if r<=tc*l:layers[w,tc,r]=z.layers[w,tc,r]
            continue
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
            width=widths[j]
            data[width,tc]=z.merged.get((width,tc),(ci[j],sv[j]))
            for r in i['R']:
                if r>rmax:continue
                s=float(counts[j,r-1])/(n*10)
                assert s<=a[j]<=route
                layers[width,tc,r]=dict(U=route,A=a[j],S=s,scans=work,reuse=reuse,active=int((uniq>0).sum()) if width==32 else None)
    z.layers.update(layers);z.merged.update(data)
    pairs=sum(int(db[:,b-1].sum())-(int(db[:,a-1].sum()) if a else 0) for _,a,b in scans)
    t4=sync_time()
    return layers,data,dict(route=t1-t,project=t2-t1,scan=t3-t2,project_scan=t3-t1,merge=t4-t3,
        projection_ranges=pr,projected_rows=sum(x[-1] for x in pr),pairs=pairs,scans=scans,
        route_resets=route_resets,cached=not scans)

def reuse(c,s,carry):
    # Change only the head input in this private worker. V5G consumes the rounded half.
    original=v.project
    def patched(ctx,col):
        if col.data_ptr()!=cols[0].data_ptr():return original(ctx,col)
        valid=carry['valid'];hd=carry['head'][:,:s[0]]
        out=hd[ctx.sorted_inverse].float()
        missing=torch.where(~valid)[0]
        for rr in missing.split(16384):
            if len(rr):
                ix=ctx.originals[rr]
                out[ctx.order[rr]]=(ctx.x[ix]-ctx.c[ctx.labels[ix]])@col
        return out
    from baseline.stpq.p7_auto_split.engine import stpq,copy
    ctx=copy.copy(c);ctx.layout=2;ctx.shape=s;ctx.inv=None
    cols=stpq.parameters(ctx,config(s))
    try:
        v.project=patched
        o=v.encode(ctx,cols,'V5G',True)
    finally:v.project=original
    idx=v.layout(ctx,'V5G',o,cols);idx['backend']='packed'
    return idx

def test_reuse(c,hw,p,lim,d):
    from .selector import select,digest
    carry={}
    z=select(c,hw,p,*lim,2,carry=carry);s=z['decision']['s']
    if not s:return
    ix=old.samples(c,128,100)
    a=encode(c,s);b=reuse(c,s,carry)
    diff={k:int((v!=b[k]).sum()) for k,v in a.items() if torch.is_tensor(v)}
    def forward(idx):
        ids,_,e=api.search(idx,c.x[ix],64,128,c.inp['L'],c.inp['mode'],details=True)
        return digest(ids),digest(e['candidates'])
    results=[forward(idx) for idx in [a,b]]
    del a,b
    measurements=[]
    for j in range(4):
        for method in ['reuse','plain'][::1 if j%2 else -1]:
            torch.cuda.reset_peak_memory_stats()
            t=sync_time();idx=reuse(c,s,carry) if method=='reuse' else encode(c,s)
            measurements.append(dict(method=method,j=j,seconds=sync_time()-t,peak=torch.cuda.max_memory_allocated()));del idx
    dump(OUT/d/'REUSE.json',dict(s=s,diff=diff,results=results,measurements=measurements,
        eligible=not any(diff.values()) and results[0]==results[1]))
