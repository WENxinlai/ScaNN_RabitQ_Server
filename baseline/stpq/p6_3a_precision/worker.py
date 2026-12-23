"""Quality-only worker. Frozen queries enter the verifier, never the quantizer."""
from .common import *
from .quant import *
from baseline.stpq.p6_build_profile.data import Context,inventory,gpu,query
from baseline.stpq.p4_mode_a.api import search
from baseline.stpq.p6_build_profile.stpq import parameters
import traceback

def load_data(ds,i):
    for p,h in i['files'].items():
        assert sha(p)==h,p
    if ds=='DBPEDIA':
        raw=np.load(i['base'],mmap_mode='r')
        z=np.load(i['split'])
        ids=z['base']
        assert ah(ids)==i['base_ids_hash']
        x=torch.empty((len(ids),raw.shape[1]),device='cuda')
        for s in range(0,len(ids),32768):
            x[s:s+32768]=torch.nn.functional.normalize(gpu(raw[ids[s:s+32768]]),dim=1)
        q=torch.nn.functional.normalize(gpu(raw[z['query']]),dim=1)
    else:
        x=gpu(np.load(i['base'],mmap_mode='r'))
        q=gpu(np.load(i['query']))
    for val,k in [(x,'base_hash'),(q,'query_hash')]:
        h=ah(val.cpu().numpy())
        assert h==i[k],(k,h,i[k])
    if 'pairs' in i:
        gt=np.load(i['gt'])
        assert ah(gt)==i['gt_hash']
        pairs=np.load(i['pairs'])['gt']
    else:
        pairs=np.load(i['gt'])['ids']
        gt=pairs
    assert pairs.shape==(len(q),100) and len(q)==(10000 if ds in ('LAION_S100','COHERE') else 1000)
    z=np.load(i['partition'])
    ctx=Context(x,gpu(z['centers']),gpu(z['labels']).long(),gpu(np.load(i['pca'])['p']))
    ctx.prepare_cr()
    ctx.inverse=torch.full((len(x),),-1,device='cuda',dtype=torch.long)
    ctx.inverse[ctx.mapping]=torch.arange(len(ctx.mapping),device='cuda')
    return ctx,q,gpu(gt[:,:10]).long(),gpu(pairs).long()

def project(ctx,col):
    raw=torch.empty((len(ctx.mapping),col.shape[1]),device='cuda')
    for st in range(0,len(raw),16384):
        ids=ctx.mapping[st:st+16384]
        raw[st:st+len(ids)]=(ctx.x[ids]-ctx.c[ctx.labels[ids]])@col
    return raw

class Pairs:
    def __init__(self,c,q,ids,cols,head):
        self.qr=[q@col for col in cols]
        db=ids.flatten()
        self.qi=torch.arange(len(db),device='cuda')//100
        rows=c.inverse[db]
        self.rows=rows.clamp_min(0)
        self.mask=rows<0
        self.exact=torch.empty_like(db,dtype=torch.float32)
        self.start=torch.empty_like(self.exact)
        for s in range(0,len(db),2048):
            sl=slice(s,s+2048)
            qi=self.qi[sl]
            self.exact[sl]=(q[qi]*c.x[db[sl]]).sum(1)
            self.start[sl]=(q[qi]*c.c[c.labels[db[sl]]]).sum(1)+(self.qr[0][qi]*head[self.rows[sl]].float()).sum(1)
    def part(self,j,rep):
        return torch.cat([dot(self.qr[j][self.qi[s:s+2048]],rep,self.rows[s:s+2048]) for s in range(0,len(self.rows),2048)])
    def error(self,m,f,bs):
        x=self.start+m+f
        def sq(v):
            return (v.masked_fill(self.mask,0).double()-self.exact.double()).square().view(-1,100)
        z=sq(x+bs['bh'][self.rows].float()+bs['bd'][self.rows].float())
        return z.mean(1).sqrt(),float(z.mean().sqrt()),float(sq(x+bs['bt'][self.rows].float()).mean().sqrt())

def run_query(c,idx,q,pt,mode):
    ids,out,e=search(idx,q,pt['tc'],pt['r'],pt['lk'],mode,details=True)
    ci=e['candidates'].long()
    orig=c.mapping[c.order[ci.clamp_min(0)]].masked_fill(ci<0,-1)
    assert torch.isfinite(out).all() and ((ids>=0)&(ids<c.n)).all()
    assert (ids.sort(1).values.diff(dim=1)>0).all()
    return ids.long(),orig

def overlap(a,b):
    v=a.sort(1).values
    pos=torch.searchsorted(v,b.contiguous()).clamp_max(v.shape[1]-1)
    return ((v.gather(1,pos)==b)&(b>=0)).sum(1)

def quality(c,gt,pred,ref,other,gist):
    ids,r=pred
    hits=overlap(ids,gt)
    cov=overlap(r,gt)
    assert (hits<=cov).all()
    bonus=torch.zeros_like(hits)
    if gist:
        edge=c.x[gt[:,-1]][:,None,:]
        missing=(c.x[gt]==edge).all(2)&~(gt[:,:,None]==ids[:,None,:]).any(2)
        extra=(c.x[ids]==edge).all(2)&~(ids[:,:,None]==gt[:,None,:]).any(2)
        bonus=torch.minimum(missing.sum(1),extra.sum(1))
    return torch.stack([hits,cov,overlap(ids,ref[0]),overlap(r,ref[1]),(ids!=ref[0]).any(1),
                        overlap(ids,other[0]),overlap(r,other[1]),(ids!=other[0]).any(1),bonus],1).short().cpu().numpy()

def build_part(ctx,cols,pairs,j,key,fp,ref):
    b=8 if j==1 else 4
    raw=project(ctx,cols[j])
    rep,stats=encode(raw,b,key,fp,ref)
    stats.pop('regression')
    # Independent reconstruction of the final short block.
    s=(len(raw)-1)//8192*8192
    code,a,*_=choose(raw[s:],b,key,fp)
    assert torch.equal(pack(code,b),rep['code'][s:]) and torch.equal(a,rep['scale'][s:])
    del raw
    return rep,stats,[cross(ctx,cols[j],rep,i) for i in (0,1)],pairs.part(j,rep)

def verify_bias(ctx,cols,head,m,f,bs,fp):
    dt=torch.float32 if fp else torch.float64
    sl=slice(0,8192)
    c=ctx.c[ctx.lenc[sl]]
    v=((ctx.x[ctx.mapping[sl]]-c).to(dt)*c.to(dt)).sum(1)
    for j,rep in enumerate([head,m,f]):
        cp=(ctx.c.to(dt)@cols[j].to(dt))[ctx.lenc[sl]]
        if j==0:
            v-=(cp*head[sl].to(dt)).sum(1)
            assert torch.equal(v.half(),bs['bh'][sl])
        else:
            v-=(cp*coordinates(rep,sl).to(dt)).sum(1)*rep['scale'][sl].to(dt)
    assert torch.equal(v.half(),bs['bt'][sl])
    assert torch.equal((v.half().float()-bs['bh'][sl].float()).half(),bs['bd'][sl])

@torch.no_grad()
def main(ds):
    uuid=device_setup()
    lk=lock()
    for p,h in lk['code'].items():assert sha(p)==h,p
    start=time.time()
    i=lk['inputs'][ds]
    dest=OUT/ds
    dest.mkdir(parents=True,exist_ok=True)
    checkpoint=CACHE/ds
    checkpoint.mkdir(parents=True,exist_ok=True)
    print('starting',ds,uuid,os.getpid(),torch.__version__,torch.version.cuda)
    c,q,gt,pairs=load_data(ds,i)
    cfg=config(ds)
    print('inputs verified',c.x.shape,gt.shape)
    def index(rep):
        z=c.index(cfg,rep,i['mode'],i['backend'])
        assert sum(inventory(z).values())==i['resident'],(inventory(z),i['resident'])
        return z
    base=c.materialize(cfg)
    cols=parameters(c,cfg)
    assert torch.equal(torch.cat(cols,1),base['p'])
    head=project(c,cols[0]).half()
    assert torch.equal(head,base['head']) and torch.isfinite(head).all()
    cr=parts(c,cols,head)
    neighbor=Pairs(c,q,pairs,cols,head)
    b0={j:build_part(c,cols,neighbor,j,'G41',0,None) for j in (1,2)}
    bs0=bias(cr[0],b0[1][2][0],b0[2][2][0])
    iso=dict(p=base['p'],reps=[head,b0[1][0],b0[2][0]],head=head,**bs0)
    for k in bs0:assert torch.equal(iso[k],base[k]),k
    idx=index(base)
    test=index(iso)
    for k,v in idx.items():
        if isinstance(v,torch.Tensor):assert torch.equal(v,test[k]),k
    old=next(x for x in read(P6/ds/'RAW_TIMINGS.json') if x['method']=='STPQ' and x['window']=='A' and x['status']=='PASS')
    checks=dict(ids_sha256=query(idx,q[:32].contiguous(),ds),centers_sha=c.c,labels_sha=c.labels,pca_sha=c.p)
    hashes={k:ah(v.cpu().numpy()) for k,v in checks.items()}
    for k,h in hashes.items():assert h==old[k],(k,h,old[k])
    baseline=[]
    audit=dict(start=start,dataset=ds,uuid=uuid,pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,hashes=hashes,
               gt=ah(gt.cpu().numpy()),pairs=ah(pairs.cpu().numpy()),n=len(c.mapping),zeros=len(c.zeros),pstar=base['pstar_sha256'],
               inventory=inventory(idx),equal_tensors=[k for k,v in idx.items() if isinstance(v,torch.Tensor)],points=[])
    for pt in i['points']:
        v=run_query(c,idx,q,pt,i['mode'])
        u=run_query(c,test,q,pt,i['mode'])
        assert all(torch.equal(x,y) for x,y in zip(u,v))
        hits=int(overlap(v[0],gt).sum())
        audit['points'].append(dict(**pt,hits=hits,top10=ah(v[0].cpu().numpy()),topR=ah(v[1].cpu().numpy())))
        dump(dest/'B0_AUDIT.json',audit)
        print('baseline',pt['tc'],hits,pt['archive_recall'])
        assert hits==round(pt['archive_recall']*len(q)*10)
        baseline.append(v)
    del test,idx
    _,rmse,_=neighbor.error(b0[1][3],b0[2][3],bs0)
    print('baseline rmse',rmse,i['rmse'])
    assert abs(rmse-i['rmse'])<1e-10
    audit.update(b0_rmse=rmse,baseline_verified=True)
    dump(dest/'B0_AUDIT.json',audit)
    del base
    stats=[]
    records=[]
    for fp in [0,1]:
        bank={}
        for j,names in [(1,M),(2,F)]:
            for key in names:
                exclusive()
                part=b0[j] if not fp and key=='G41' else build_part(c,cols,neighbor,j,key,fp,b0[j][0])
                bank[j,key]=part
                stats.append(part[1])
                print('segment',fp,j,key)
        dump(dest/'SEGMENTS.json',stats)
        for m,f in itertools.product(M,F):
            exclusive()
            a,b=bank[1,m],bank[2,f]
            tensors=[x[0][k] for x in (a,b) for k in ('code','scale')]
            versions=[t._version for t in tensors]
            for bp in [0,1]:
                name=spec(m,f,f'P{fp}{bp}')
                bs=bias(cr[bp],a[2][bp],b[2][bp])
                verify_bias(c,cols,head,a[0],b[0],bs,bp)
                rep=dict(p=iso['p'],head=head,reps=[head,a[0],b[0]],**bs)
                idx=index(rep)
                err,rms,tot=neighbor.error(a[3],b[3],bs)
                assert torch.isfinite(err).all()
                current=[run_query(c,idx,q,pt,i['mode']) for pt in i['points']]
                if not bp:other=current;first=bs
                metrics=np.stack([quality(c,gt,x,y,z,ds=='GIST') for x,y,z in zip(current,baseline,other)])
                assert [t._version for t in tensors]==versions
                row=dict(dataset=ds,spec=name,m=m,f=f,p=f'P{fp}{bp}',rmse=rms,total_rmse=tot,resident=i['resident'],
                         beta_vs_b0={k:quantiles((bs[k].float()-bs0[k].float()).abs()) for k in bs},
                         beta_only={k:quantiles((bs[k].float()-first[k].float()).abs()) for k in bs})
                if name=='G41_G41_P00':assert all(torch.equal(x,y) and torch.equal(r,s) for (x,r),(y,s) in zip(current,baseline))
                np.savez_compressed(checkpoint/(name+'.npz'),metrics=metrics,error=err.cpu().numpy())
                records.append(row)
                dump(dest/'SPECS.json',records)
                print('completed',len(records),name)
                del idx
        del bank
    for k in ['metrics','error']:
        comb=[]
        for rec in records:
            with np.load(checkpoint/(rec['spec']+'.npz')) as z:comb.append(z[k])
        np.savez_compressed(dest/(k+'.npz'),data=np.stack(comb))
    audit.update(end=time.time(),specs=len(records),points=len(records)*len(i['points']),segments=len(stats),status='PASS')
    dump(dest/'AUDIT.json',audit)
if __name__=='__main__':
    try:main(sys.argv[1])
    except Exception:
        dump(OUT/sys.argv[1]/('failure_'+str(time.time_ns())+'.json'),dict(error=traceback.format_exc()))
        raise
