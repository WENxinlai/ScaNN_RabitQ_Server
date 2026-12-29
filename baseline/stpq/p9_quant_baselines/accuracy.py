from common import *
from baseline.stpq.p7_auto_split import formal as f
from baseline.stpq.p8_5_transfer import worker as w
from baseline.stpq.pure_quant_comparison.codec import Estimator
from gpu import native,dh,torch
import gc
def rank(scores):
    # 257th detects cutoff ties. Use stable secondary ID sorting also inside the top set.
    val,ids=scores.topk(257,1)
    tied=(val[:,255]==val[:,256]).nonzero().flatten()
    if len(tied):
        for j in tied:ids[j]=scores[j].argsort(descending=True,stable=True)[:257]
    ids=ids.sort(dim=1).values
    return ids.gather(1,scores.gather(1,ids).argsort(dim=1,descending=True,stable=True))[:,:256]
def score(c,z,m,q,gt,cl,routed,qi,db,truth):
    n,d=c.x.shape
    sm=m=='SMQ';ra=m=='RaBitQ'
    data=torch.empty_like(c.x)
    bias=torch.zeros(n,device='cuda')
    head=[]
    if sm:
        idx=f.encode(c,z['s'])
        assert w.fingerprint(idx)==z['hashes']
        inv=w.validate(c,idx,z['s'])
        qr=q@idx['p']
        ref=f.rmse(c,z['s'],idx,q,gt)
        for r in [32,64,128,256]:
            _,_,e=f.api.search(idx,q,64,r,32 if d!=960 else 16,c.inp['mode'],details=True)
            assert torch.equal(e['clusters'],cl)
            j=e['candidates'].long();orig=c.originals[j.clamp_min(0)].masked_fill(j<0,-1)
            hits=int(f.v.overlap(orig,gt[:,:10]).sum())
            head.append(dict(R=r,route=routed.mean(),retained=hits/(10*len(q)),conditional=hits/routed.sum(),hits=hits))
        col=idx['p']
    elif ra:
        obj,inv=native(c)
        est=Estimator(obj,c.mapping,c.zeros,c.c,c.labels,n,d,'individual')
        col=est.rotation;qr=q@col
    else:
        inv=dict(vectors=len(c.mapping)*d*2,centers=2000*d*4,norms=8000,offsets=8004,ids=n*8)
        qr=q
    sums=torch.zeros(4,dtype=torch.double,device='cuda')
    for ids in torch.arange(n,device='cuda').split(4096):
        l=c.labels[ids];v=c.x[ids];cc=c.c[l]
        good=c.inverse[ids]>=0
        if sm:
            rr=c.sorted_inverse[c.inverse[ids].clamp_min(0)]
            k=idx['far'][rr]
            decoded=torch.cat([idx['head'][rr].float(),(idx['mid'][rr].float()-127.5)*idx['scale_mid'][rr,None],
                (torch.stack([k&15,k>>4],2).flatten(1).float()-7.5)*idx['scale_far'][rr,None]],1)
            data[ids]=decoded
            bias[ids]=idx['beta_aux'][rr].float()+(0 if c.inp['mode']==2 else idx['beta_head'][rr].float())
            rec=decoded@col.T+cc
        elif ra:
            rr=est.order[c.inverse[ids].clamp_min(0)]
            l=c.labels[ids];l[~good]=c.lenc[0]
            xu=est.decode_native(rr,l)
            a=est.factors[rr]
            decoded=-.5*a[:,1,None]*xu
            data[ids]=decoded
            bias[ids]=(1-est.rc[l].square().sum(1)-a[:,0])*.5
            rec=decoded@col.T+cc
        else:
            rec=v.half().float()
            data[ids]=rec
        sums+=torch.stack([t[good].double().square().sum() for t in (v-rec,v-cc,v,cc)])
    data[c.zeros]=0;bias[c.zeros]=0
    ci=q@c.c.T if sm else qr@est.rc.T if ra else None
    pred=[]
    for ss,dd in zip(qi.split(4096),db.split(4096)):
        y=(qr[ss]*data[dd]).sum(1)+bias[dd]
        if ci is not None:y+=ci[ss,c.labels[dd]]
        y[c.inverse[dd]<0]=0
        pred.append(y)
    pred=torch.cat(pred)
    stats=errors((pred.double()-truth.double()).cpu().numpy())
    check=None
    if sm:
        check=abs(ref-stats['near100']['rmse'])
        assert check<1e-6,check
    if ra:
        check=(est.score(q[qi[:2048]],db[:2048])[0]-pred[:2048]).abs().max().item()
        assert check<2e-6,check
        obj.close()
    assert torch.isfinite(data).all()
    answer=[]
    for lo in range(0,len(q),96):
        sl=slice(lo,lo+96)
        val=qr[sl]@data.T
        val+=bias
        if ci is not None:val+=ci[sl][:,c.labels]
        mask=torch.zeros((len(val),2000),device='cuda',dtype=torch.bool)
        mask.scatter_(1,cl[sl].long(),True)
        val.masked_fill_(~mask[:,c.labels],-torch.inf)
        val[:,c.zeros]=0
        answer.append(rank(val))
    top=torch.cat(answer)
    ratios=retention(gt.cpu().numpy(),top.cpu().numpy(),routed)
    save(f'{dataset}/{m}.json',dataset=dataset,method=m,errors=stats,retention=ratios,head=head,inventory=inv,
        check=check,nmse=float(sums[0]/sums[1]),original=float(sums[0]/sums[2]),rank_sha=dh(top))
    print(m,stats['near100']['rmse'],ratios[-1])
def run(d,c,z,mode):
    global dataset
    dataset=d
    assert (f.OUT/d/'TEST_READ.json').is_file()
    q,gt=f.test(d)
    assert dh(q)==z['test']['query'] and z['test']['gt'] in (dh(gt),dh(gt.int()))
    cl=f.api.route(c.c,c.c.square().sum(1),q,64)[0]
    routed=((c.labels[gt[:,:10],None]==cl[:,None,:]).any(2)|(c.inverse[gt[:,:10]]<0)).cpu().numpy()
    a,b=pairs(len(q),len(c.x))
    qi=torch.cat([f.gpu(a),torch.arange(len(q),device='cuda').repeat_interleave(100)])
    db=torch.cat([f.gpu(b),gt.flatten()])
    truth=torch.cat([(q[u]*c.x[v]).sum(1) for u,v in zip(qi.split(4096),db.split(4096))])
    np.savez(tmp/(d+'.npz'),q=q.cpu().numpy(),gt=gt.cpu().numpy(),cl=cl.cpu().numpy(),routed=routed,truth=truth.cpu().numpy())
    if d=='DBPEDIA' and not (tmp/'db.npy').exists():
        np.save(tmp/'db.npy',c.x.cpu().numpy())
    save(d+'/INPUT.json',query=dh(q),top100=dh(gt),top10=dh(gt[:,:10]),route=dh(cl),routed=digest(routed),truth=dh(truth),
        random=digest(np.stack([a,b])),zeros=len(c.zeros),scans=float(c.offsets.diff()[cl].double().sum()/len(q)))
    if mode=='export':return
    for m in ['FP16','SMQ','RaBitQ']:
        if not (out/d/(m+'.json')).exists():
            gc.collect();torch.cuda.empty_cache();w.check()
            score(c,z,m,q,gt,cl,routed,qi,db,truth)
