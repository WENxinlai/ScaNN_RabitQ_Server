"""Formal data and measured throughput. Never imported by a selector."""
from .engine import *
from baseline.stpq.p6_build_profile.instrument import Peak
from baseline.stpq.p6_3a_precision.worker import Pairs
from baseline.stpq.p4_mode_a.data import data_dir
import gc,traceback
def test(ds):
    lock=locked('SELECTOR_LOCK')
    first=time.time();assert first>lock['time']
    f=locked()['formal'][ds]
    if ds in ('COHERE','GIST'):
        from baseline.stpq.equal_bit_offline.common import verified_inputs
        arrays,_,_,pairs,_=verified_inputs(ds)
        q=gpu(arrays[1]);gt=pairs['gt']
        assert np.array_equal(np.array(arrays[2])[:,:10],gt[:,:10])
        gh=ah(np.array(arrays[2])[:,:10])
    else:
        d=data_dir(ds)
        if ds=='DBPEDIA':
            x=np.load(d/'source_vectors.npy',mmap_mode='r')
            q=torch.nn.functional.normalize(gpu(x[np.load(d/'split_ids.npz')['query']]),dim=1)
        else:q=gpu(np.load(d/'query.npy',mmap_mode='r'))
        gt=np.load(d/'gt.npz')['ids'];gh=ah(gt[:,:10])
    assert gh==f['gt_hash'] and ah(q.cpu().numpy())==f['query_hash'] and gt.shape==(len(q),100)
    audit=OUT/ds/'TEST_READ.json'
    if not audit.exists():dump(audit,dict(first=first,query=f['query_hash'],gt=gh,top100=ah(gt),selector=sha(OUT/'SELECTOR_LOCK.json')))
    return q,gpu(gt).long()
def make(c,s):
    if s:
        idx=encode(c,s)
        return idx,inventory(idx)
    n=native.Native(c.x[c.mapping],c.c,c.lenc.to(torch.uint32))
    assert torch.equal(n.labels().long(),c.lenc)
    inv={x['name']:x['bytes'] for x in n.inventory() if x['kind']=='index'}
    inv.update(mapping=8*c.n)
    assert sum(inv.values())==c.meta['cap_bytes'],inv
    return n,inv
def rmse(c,s,i,q,gt):
    cols=i['p'].split(s,dim=1)
    sub=copy.copy(c);sub.inverse=c.inverse.clone();sub.inverse[c.originals]=torch.arange(len(c.originals),device='cuda')
    p=Pairs(sub,q,gt,cols,i['head'])
    parts=[p.part(j,dict(code=i[k],scale=i['scale_'+k],bits=b,d=s[j])) for j,k,b in [(1,'mid',8),(2,'far',4)]]
    bh=i['beta_head'].float();ba=i['beta_aux'].float()
    err=p.start+parts[0]+parts[1]+(ba if c.inp['mode']==2 else bh+ba)[p.rows]
    return float((err.masked_fill(p.mask,0).double()-p.exact.double()).square().mean().sqrt())
def query(c,i,q,tc,r):
    if r==0:return native.query(i,q,c.mapping,c.zeros,tc)
    return api.search(i,q,tc,r,c.inp['L'],c.inp['mode'])[0]
def quality(c,i,q,gt,tc,r):
    if not r:
        ids=query(c,i,q,tc,r)
        return v.overlap(ids,gt),dict()
    ids,_,e=api.search(i,q,tc,r,c.inp['L'],c.inp['mode'],details=True)
    ci=e['candidates'].long()
    orig=c.originals[ci.clamp_min(0)].masked_fill(ci<0,-1)
    cl=e['clusters'];l=c.inp['L']
    g=(cl[:,None,:]==c.labels[gt][:,:,None])
    u=g.any(2)
    ranks=g.int().argmax(2)
    pos=(ranks[:,:,None]*l+torch.arange(l,device='cuda')).flatten(1)
    rr=e['local_rows'].gather(1,pos).reshape(len(q),10,l)
    a=((c.originals[rr.long().clamp_min(0)]==gt[:,:,None])&(rr>=0)).any(2)&u
    vals=[u.sum(1),a.sum(1),v.overlap(orig,gt),v.overlap(ids,gt)]
    assert all(bool((x>=y).all()) for x,y in zip(vals,vals[1:]))
    U,A,S,F=[int(x.sum())/gt.numel() for x in vals]
    return vals[-1],dict(U=U,A=A,S=S,scans=float(c.offsets.diff()[cl.long()].double().sum()/len(q)),route_loss=1-U,local_loss=U-A,merge_loss=A-S,rerank_loss=S-F)
def timing(c,q,pts,indexes):
    times={p:[] for p in pts}
    for j in range(5):
        for direction in [1,-1]:
            check()
            for s,tc,r in pts[::direction]:
                i=indexes[s]
                for _ in range(2):ids=query(c,i,q,tc,r)
                sample=[]
                for _ in range(3):
                    start=sync_time();ids=query(c,i,q,tc,r);sample.append(sync_time()-start)
                times[s,tc,r].append(sample)
            check()
    return times
def record(c,q,gt,p,indexes,times):
    s,tc,r=p;start=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    ids=query(c,indexes[s],q,tc,r)
    peak=torch.cuda.max_memory_allocated()-start
    assert ((ids>=0)&(ids<c.n)).all()
    hits,z=quality(c,indexes[s],q,gt[:,:10],tc,r)
    assert torch.equal(hits,v.overlap(ids,gt[:,:10]))
    m=stats(np.mean(times,1))
    return dict(s=s,C=tc,R=r,L=c.inp['L'],batch=len(q),recall=int(hits.sum())/(len(q)*10),qps=len(q)/m['median'],**m,**z,torch_query_extra=peak,raw=times),hits.cpu().numpy().astype('u1')
def name(s):
    return '_'.join(map(str,s)) if s else 'cuVS'
def run(ds):
    uuid=check();locked('SELECTOR_LOCK');api.extension('fp16')
    dest=OUT/ds/'curve';dest.mkdir(exist_ok=True)
    c=base(ds,False);q,gt=test(ds)
    for s in [()]+[tuple(x) for x in locked('SELECTOR_LOCK')['reference'][ds]]:
        out=dest/(name(s)+'.json')
        if out.exists():continue
        i=None
        try:
            gc.collect();torch.cuda.empty_cache()
            i,inv=make(c,s)
            error=rmse(c,s,i,q,gt) if s else None
            pts=[(s,t,r) for t in TCS for r in (RS[ds] if s else [0]) if t*LK[ds]>=r]
            times=timing(c,q,pts,{s:i})
            rows=[];counts=[]
            for p in pts:
                z,h=record(c,q,gt,p,{s:i},times[p]);counts.append(h);rows.append(z)
            np.savez_compressed(CACHE/ds/(name(s)+'_hits.npz'),hits=np.stack(counts))
            dump(out,dict(uuid=uuid,inventory=inv,rmse=error,points=rows,hits_hash=ah(np.stack(counts))))
            print(ds,s,len(rows),time.time())
        except Exception:
            traceback.print_exc()
            dump(dest/(name(s)+f'.failed_{time.time_ns()}'),dict(error=traceback.format_exc()))
        finally:
            if i is not None and not s:i.close()
            del i
    if len(list(dest.glob('*.json')))==len(locked('SELECTOR_LOCK')['reference'][ds])+1:dump(dest.parent/'formal.done',dict(time=time.time()))
if __name__=='__main__':run(sys.argv[1])
