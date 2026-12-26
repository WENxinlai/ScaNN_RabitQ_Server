"""Post-lock base-only checks. No feedback to the benchmark or ranking."""
from .model import *
from baseline.stpq.equal_bit_p06.codec import decode,unpack
def verify(ds):
    root=OUT/ds;dev=check()
    cfg=locked('SELECTOR_LOCK')['choices'][ds]
    model=locked('DEVICE_MODEL')
    sset={tuple(z['s']) for z in cfg.values() if z['s']}
    old.extension();api.extension('fp16')
    c=base(ds)
    ids=old.samples(c,256,100);q=c.x[ids]
    scores,g=dense(c,q,ids);gt=g[:,:10]
    # Check the complete library on a disjoint random residual sample.
    db=gpu(np.random.default_rng(901).choice(np.setdiff1d(c.mapping.cpu().numpy(),ids.cpu().numpy()),2048,replace=False))
    x=c.x[db]-c.c[c.labels[db]]
    checks=[]
    for s in sorted(sset):
        idx=encode(c,s,db)
        cols=idx['p'].split(s,1)
        raw=x@cols[0]
        checks.append(dict(s=s,b=16,actual=float((raw-idx['head'].float()).square().sum()/raw.square().sum()),pred=0))
        for j,k,b in [(1,'mid',8),(2,'far',4)]:
            xj=x@cols[j]
            d=s[j];code=idx[k]
            rep=dict(code=code,scale=idx['scale_'+k],bits=b,d=d)
            xhat=decode(rep,slice(None))
            u=unpack(code,b,d)
            delta=(xj-xhat).square().sum()/xj.square().sum()
            assert torch.equal(v.quant.pack(u,b),code)
            checks.append(dict(s=s,b=b,actual=float(delta),pred=model['coeff'][f'{b}/{d}']))
    csv_write(root/'ENERGY_CHECK.csv',checks)
    cl,ip=old.route(c.c,c.c.square().sum(1),q,256)
    rank=[];test=[]
    hmax=max(s[0] for s in sset)
    sc,rr,stuff=local(c,q,ids,cl,ip,hmax)
    head,qh,args,beta,ex,n=stuff
    for tc in c.inp['C']:
        if tc>256:break
        direct,vals=old.route(c.c,c.c.square().sum(1),q,tc)
        order=cl[:,:tc]
        rank.append(dict(C=tc,diff=int((direct!=order).sum()),different_sets=int((direct.sort(1).values!=order.sort(1).values).sum())))
        qi,ra,ptr,_,cs=old.prepare(direct.int(),vals,len(c.c))
        limit=tc*c.inp['L']
        for h in set(s[0] for s in sset):
            ss,b=api.extension('fp16').stage1(head[:,:h].contiguous(),qh[:,:h].contiguous(),c.offsets,qi,ra,ptr,cs,beta[h//32-1],tc,c.inp['L'],True,ex)
            pred,_=merge(sc[h//32-1,:,:limit],rr[h//32-1,:,:limit],c.originals,min(limit,max(c.inp['R'])))
            for r in c.inp['R']:
                if r>limit:continue
                prod,_=old.merge(ss,b,c.originals,r)
                out=pred[:,:r]
                p0=int(v.overlap(prod,gt).sum());p1=int(v.overlap(out,gt).sum())
                test.append(dict(C=tc,h=h,R=r,prefix_hits=p1,direct_hits=p0,diff_pp=(p1-p0)*100/gt.numel(),overlap=float(v.overlap(prod,out).float().mean()/r)))
    # Independent small exhaustive reference and tie diagnosis.
    sample=c.x[:8192];tiny=q[:32]@sample.T
    tiny.masked_fill_(ids[:32,None]==torch.arange(len(sample),device='cuda'),-torch.inf)
    _,a=old.topk(tiny,torch.arange(len(sample),device='cuda')[None],10)
    b=tiny.argsort(dim=1,descending=True,stable=True)[:,:10]
    # Full corpus FP32 direct scores vs the streaming Top10.
    direct=q[:8]@c.x.T
    direct.scatter_(1,ids[:8,None],-torch.inf)
    _,exact=old.topk(direct,torch.arange(c.n,device='cuda')[None],10)
    dump(root/'VALIDATION.json',dict(time=time.time(),uuid=dev,tiny_diff=int((a!=b).sum()),full_set_diff=int((10-v.overlap(gt[:8],exact)).sum()),full_diff=int((gt[:8]!=exact).sum()),ties=int((scores[:,9]==scores[:,10]).sum()),ranks=rank,points=test))
    dump(root/'verify.done',dict(time=time.time()))
if __name__=='__main__':verify(sys.argv[1])
