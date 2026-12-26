"""Post-decision paired bias audit with fixed routing, and true all-base labels."""
from .model import *
def run(ds):
    check();root=OUT/ds
    old.extension();api.extension('fp16')
    c=base(ds)
    ids=old.samples(c,256,100);q=c.x[ids];cl,vals=old.route(c.c,c.c.square().sum(1),q,256)
    truth=dense(c,q,ids)[1][:,:10]
    subsets={'full':c.mapping,'pca':c.mapping[gpu(np.random.default_rng(100).choice(len(c.mapping),100000,replace=False))]}
    for k in (200,400):
        keep=torch.zeros(2000,dtype=torch.bool,device='cuda')
        keep[gpu(np.random.default_rng(100).permutation(2000)[:k])]=True
        subsets[str(k)]=torch.where(keep[c.labels])[0]
    result=[];l=c.inp['L']
    for tag,pool in subsets.items():
        check()
        ix=torch.full((len(c.x),),-1,device='cuda',dtype=torch.long)
        ix[pool]=torch.arange(len(pool),device='cuda')
        sub=init(Context(c.x[pool],c.c,c.labels[pool],c.p),c.inp)
        sub.sorted_inverse=torch.cat((sub.sorted_inverse,gpu([-1])))
        sub.inverse=torch.cat((sub.inverse,gpu([-1])))
        ex=ix[ids]
        g=pool[dense(sub,q,ex)[1][:,:10]]
        h=min(256,c.d-64)
        sc,rr,k=local(sub,q,ex,cl,vals,h)
        hist=sub.offsets.diff()[cl]
        for tc in TCS:
            if tc>256:continue
            rmax=min(tc*l,max(c.inp['R']))
            ci,_=merge(sc[:,:,:tc*l],rr[:,:,:tc*l],sub.originals,rmax)
            ci=pool[ci.clamp_min(0)].masked_fill(ci<0,-1)
            for label,gt in [('global',truth),('sub',g)]:
                routed=((cl[:,:tc,None]==c.labels[gt][:,None,:]).any(1))&(ix[gt]>=0)
                a=rr[:,:,:tc*l]
                # Gather only the corresponding cluster's local list per true neighbor.
                ranks=(cl[:,:tc,None]==c.labels[gt][:,None,:]).int().argmax(1)
                at=(ranks[:,:,None]*l+torch.arange(l,device='cuda')).flatten(1)
                rows=a.gather(2,at[None].expand(len(a),-1,-1)).reshape(len(a),len(q),10,l)
                local_ids=pool[sub.originals[rows.long().clamp_min(0)]]
                H=(((local_ids==gt[None,:,:,None])&(rows>=0)).any(-1)&routed[None]).sum((1,2)).cpu().numpy()/gt.numel()
                mat=(ci[:,:,:,None]==gt[None,:,None,:]).any(-1).cumsum(-1).sum(1).cpu().numpy()/gt.numel()
                routes=float(routed.sum())/gt.numel()
                workload=hist[:,:tc]
                meta=dict(competition=tag,gt=label,probes=tc,active=float((workload>0).sum())/len(q),scans=int(workload.sum()),U=routes,A_removed=int((ix[truth]<0).sum())/gt.numel())
                for j in range(len(H)):
                    for r in c.inp['R']:
                        if r<=rmax:result.append(dict(**meta,h=(j+1)*32,R=r,A=H[j],S=mat[j,r-1]))
        del sc,rr,k,sub
    csv_write(root/'BIAS.csv',result)
    dump(root/'bias.done',dict(time=time.time()))
if __name__=='__main__':run(sys.argv[1])
