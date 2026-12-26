from .gpu import *
from baseline.stpq.p7_auto_split.model import local,merge,v
def compare(a,b):
    ct=torch.bincount(2000*a.lenc+b.lenc,minlength=4000000).view(2000,2000)
    row=ct.max(1).values.sum();col=ct.max(0).values.sum()
    n=len(a.mapping)
    out=dict(labels=ah(b.lenc.cpu().numpy()),centers=ah(b.c.cpu().numpy()),pca=ah(b.p.cpu().numpy()),
        row_purity=float(row)/n,col_purity=float(col)/n,permutation=bool(row==n and col==n),
        spectral_change=np.linalg.norm(a.ev-b.ev)/np.linalg.norm(a.ev))
    cross=(a.p.T@b.p).square();out['axis_overlap']=float(cross.diag().mean())
    for j in (32,min(128,a.d),min(224,a.d)):
        out[f'subspace_{j}']=float(cross[:j,:j].sum())/j
        out[f'gap_{j}']=float((a.ev[j-1]-a.ev[j])/max(a.ev[j-1],1e-30))
    return out
def verify(c):
    ids=old.samples(c,128,100);q=c.x[ids];gt=old7.dense(c,q,ids)[1][:,:10]
    cl,ip=old.route(c.c,c.c.square().sum(1),q,256)
    sc,rr,stuff=local(c,q,ids,cl,ip,min(256,c.d-64))
    head,qh,args,beta,ex,n=stuff
    rows=[]
    for tc in [64,256]:
        direct,vals=old.route(c.c,c.c.square().sum(1),q,tc)
        qi,ra,ptr,_,cs=old.prepare(direct.int(),vals,len(c.c))
        limit=tc*c.inp['L']
        for h in range(32,head.shape[1]+1,32):
            ss,b=api.extension('fp16').stage1(head[:,:h].contiguous(),qh[:,:h].contiguous(),c.offsets,qi,ra,ptr,cs,beta[h//32-1],tc,c.inp['L'],True,ex)
            pred,_=merge(sc[h//32-1,:,:limit],rr[h//32-1,:,:limit],c.originals,max(c.inp['R']))
            for r in c.inp['R']:
                prod,_=old.merge(ss,b,c.originals,r)
                out=pred[:,:r]
                p0=int(v.overlap(prod,gt).sum());p1=int(v.overlap(out,gt).sum())
                rows.append(dict(C=tc,h=h,R=r,prefix_hits=p1,direct_hits=p0,diff_pp=(p1-p0)*100/gt.numel(),overlap=float(v.overlap(prod,out).float().mean()/r)))
    return rows
def main(ds):
    prepare();hw=lock75('PARAMETERS');c=load(ds);dest=OUT/ds
    csv_write(dest/'EQUIVALENCE.csv',verify(c))
    if ds not in ('DEEP256','LAION_S100','DBPEDIA'):return
    records=[]
    for j in range(3):
        for kind in ('frozen','seed','pca','partition'):
            check()
            if kind=='partition':z=fresh(c.x,c.inp)
            elif kind=='pca':z=fit(init(Context(c.x,c.c,c.labels),c.inp))
            else:z=c
            seed=[42,100,2026][j] if kind=='seed' else 100
            sel,act,_,_=old7.select(z,120,hw,seed=seed)
            goals=c.inp['targets']
            scores=[]
            for s in sel['selected']:
                u=[x for x in act if x['s']==s]
                if all(any(x['F']>=g for x in u) for g in goals):
                    scores.append(max(min(x['cost'] for x in u if x['F']>=g)/sel['joint']['bounds'][g] for g in goals))
            scores.sort()
            records.append(dict(kind=kind,j=j,seed=seed,s=sel['joint']['s'],seconds=sel['seconds'],score_margin=scores[1]-scores[0] if len(scores)>1 else None,
                                ids=ah(old.samples(z,256,seed).cpu().numpy()),**compare(c,z)))
            del z
            csv_write(dest/'CONTROL.csv',records)
if __name__=='__main__':main(sys.argv[1])
