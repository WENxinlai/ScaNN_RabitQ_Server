from .engine import *
def dense(c,q,ids,cl=None,k=11):
    mask=None
    if cl is not None:
        mask=torch.zeros((len(q),len(c.c)),dtype=torch.bool,device='cuda')
        mask.scatter_(1,cl,True)
    vs=[];ii=[]
    for j in range(0,c.n,65536):
        x=c.x[j:j+65536];db=torch.arange(j,j+len(x),device='cuda')
        s=q@x.T
        if mask is not None:s.masked_fill_(~mask[:,c.labels[db]],-torch.inf)
        s.masked_fill_(ids[:,None]==db,-torch.inf)
        v,i=old.topk(s,db[None],k);vs.append(v);ii.append(i)
    return old.topk(torch.cat(vs,1),torch.cat(ii,1),k)
def grouped(c,q,ids,cl):
    n,l=cl.shape
    sizes=np.diff(c.offset_cpu)
    counts=cl.flatten().bincount(minlength=len(c.c)).cpu().numpy()
    qi=cl.flatten().argsort(stable=True);start=gpu(counts.cumsum()-counts)
    vals=torch.full((n*l,10),-torch.inf,device='cuda')
    keys=torch.full_like(vals,-1,dtype=torch.long)
    groups={}
    for j,(a,b) in enumerate(zip(sizes,counts)):
        if a and b:groups.setdefault((1<<(int(a)-1).bit_length(),1<<(int(b)-1).bit_length()),[]).append(j)
    for (a,b),cs in groups.items():
        step=max(1,65536//a)
        for j in range(0,len(cs),step):
            g=gpu(cs[j:j+step])
            ax=torch.arange(a,device='cuda')
            bx=torch.arange(b,device='cuda')
            rows=c.offsets[g,None]+ax
            pos=qi[(start[g,None]+bx).clamp_max(n*l-1)]
            valid=bx<gpu(counts)[g,None]
            db=c.originals[rows.clamp_max(len(c.mapping)-1)]
            s=torch.bmm(q[pos//l],c.x[db].transpose(1,2))
            s.masked_fill_((rows>=c.offsets[g+1,None])[:,None,:]|(db[:,None,:]==ids[pos//l,None]),-torch.inf)
            v,i=old.topk(s.flatten(0,1),db[:,None,:].expand(-1,b,-1).flatten(0,1),10)
            vals[pos[valid]]=v.view(-1,b,10)[valid];keys[pos[valid]]=i.view(-1,b,10)[valid]
    v=vals.view(n,-1);i=keys.view(n,-1)
    if len(c.zeros):
        hit=(cl[:,:,None]==c.labels[c.zeros]).any(1)
        v=torch.cat([v,torch.zeros_like(hit,dtype=v.dtype).masked_fill(~hit,-torch.inf)],1)
        i=torch.cat([i,c.zeros[None].expand(n,-1)],1)
    return old.topk(v,i,10)
def rep(c,cl,h,legacy=False):
    active=torch.zeros(2000,device='cuda',dtype=torch.bool)
    active[cl.flatten()]=True
    rows=torch.where(active[c.labels[c.originals]])[0]
    head=torch.empty((len(c.mapping),h),device='cuda',dtype=torch.half)
    beta=torch.empty((h//32,len(head)),device='cuda',dtype=torch.half)
    dt=torch.float64 if legacy else torch.float32
    cp=c.c.to(dt)@c.p[:,:h].to(dt)
    for j in range(0,len(rows),32768):
        rr=rows[j:j+32768];ix=c.originals[rr];lab=c.labels[ix];center=c.c[lab]
        x=c.x[ix]-center;hd=(x@c.p[:,:h]).half();head[rr]=hd
        cr=(center.to(dt)*x.to(dt)).sum(1)
        block=(cp[lab]*hd.to(dt)).reshape(len(ix),-1,32).sum(2).cumsum(1)
        beta[:,rr]=(cr[:,None]-block).T.half()
    return head,beta,len(rows)
def local(c,q,ids,cl,vals,h,legacy=False):
    qi,ra,ptr,_,cs=old.prepare(cl.int().contiguous(),vals.contiguous(),len(c.c))
    head,beta,n=rep(c,cl,h,legacy)
    qh=(q@c.p[:,:h]).half().contiguous()
    ex=c.sorted_inverse[c.inverse[ids]].int()
    args=(c.offsets,qi,ra,ptr,cs)
    s,row=old.extension().prefix_scan(head,qh,*args,beta,cl.shape[1],c.inp['L'],ex)
    return s,row,(head,qh,args,beta,ex,n)
def audit(c,kk,gt,cand):
    hd,qh,args,beta,ex,n=kk;out=[]
    for j in range(len(beta)):
        h=(j+1)*32
        ss,rr=api.extension('fp16').stage1(hd[:,:h].contiguous(),qh[:,:h].contiguous(),*args,beta[j],64,c.inp['L'],True,ex)
        pred,_=old.merge(ss,rr,c.originals,128)
        cov=lambda v:float((v[:,:,None]==gt[:,None,:]).any(1).float().mean())
        diff=(cov(pred)-cov(cand[j]))*100
        out.append(dict(h=h,prod=cov(pred),delta_pp=diff,passed=abs(diff)<=.05001,overlap=float(v.overlap(pred,cand[j]).float().mean()/128)))
    return out
def once(c,method,verify):
    old.LK[c.ds]=c.inp['L'];t=sync_time();torch.cuda.reset_peak_memory_stats()
    if method=='P5':
        z,kept=old.scan(c,keep=True)
        cov=z['coverage'];gt=gpu(kept['gt']);times=z['times'];cand=gpu(kept['candidates']);ids=kept['ids'];q=kept['q']
    else:
        ids=old.samples(c,256,100);q=c.x[ids]
        cl,vals=old.route(c.c,c.c.square().sum(1),q,64)
        a=sync_time()
        _,gt=dense(c,q,ids,cl,10) if method!='Grouped' else grouped(c,q,ids,cl)
        b=sync_time()
        if method=='Shared':
            s,row,kk=local(c,q,ids,cl,vals,min(256,c.d-64),True)
        else:
            qi,ra,ptr,_,cs=old.prepare(cl.int(),vals,len(c.c));head,beta,n=old.representation(c,cl)
            qh=(q@c.p)[:,:head.shape[1]].half().contiguous()
            s,row=old.extension().prefix_scan(head,qh,c.offsets,qi,ra,ptr,cs,beta,64,c.inp['L'],c.sorted_inverse[c.inverse[ids]].int())
        g=sync_time()
        cand,_=old.merge(s,row,c.originals,128)
        cov={str(32*(j+1)):float(x) for j,x in enumerate((cand[:,:,:,None]==gt[None,:,None,:]).any(2).sum((1,2)).cpu().numpy()/2560)}
        times=dict(setup=a-t,gt=b-a,prefix=g-b,merge=sync_time()-g)
    picks={p:decide(c.meta,cov,c.meta['cap_bytes']*p//100)['selected'] for p in (100,120)}
    res=dict(seconds=sync_time()-t,peak=torch.cuda.max_memory_allocated(),coverage=cov,picks=picks,stages=times)
    if verify and method=='Shared':res['production']=audit(c,kk,gt,cand)
    if verify:return res,(gt,cand,(q[:,None,:]*c.x[gt]).sum(2))
    return res,None
def run(ds):
    dev=check();dest=OUT/ds
    old.extension();api.extension('fp16')
    c=base(ds);methods=['P5','Dense','Grouped','Shared'];rows=[]
    for trial in range(6):
        for m in methods if trial%2==0 else methods[::-1]:
            z,k=once(c,m,trial==0)
            if not trial:
                if m=='P5':ref=k
                z.update(gt_id_diff=int((ref[0]!=k[0]).sum()),max_score_diff=float((ref[2]-k[2]).abs().max()),overlap=float(v.overlap(ref[1].flatten(0,1),k[1].flatten(0,1)).float().mean()/128),ties=int((k[2].diff(1,1)==0).sum()))
            rows.append(dict(trial=trial,method=m,uuid=dev,**z))
            print(ds,m,trial,z['seconds'],flush=True)
        check();dump(dest/'PROBE.json',rows)
    dump(dest/'probe.done',dict(time=time.time()))
if __name__=='__main__':run(sys.argv[1])
