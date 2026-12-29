from common import *
import gc,copy
from baseline.stpq.p8_5_transfer import stream,worker as w,core as p
from baseline.stpq.p7_auto_split import engine as f
from baseline.stpq.pure_quant_comparison.codec import Estimator
torch=w.torch
dh=w.selector.digest
def clk():
    torch.cuda.synchronize()
    return time.perf_counter()
def prep(d):
    uid=w.check()
    z=load('LOCK.json')['inputs'][d]
    assert p.sha(out/'LOCK.json')==(out/'LOCK.sha256').read_text().strip()
    assert p.sha(p.path(d+'/INPUT'))==z['input']
    i=p.locked(d+'/INPUT')['input']
    x,_=stream.stream(d,i,False)
    file=p.CACHE/d/'P_1.npz'
    assert p.sha(file)==z['state_hash']
    with np.load(file) as y:
        c=f.init(f.Context(x,f.gpu(y['centers']),f.gpu(y['labels']).long(),f.gpu(y['p'])),i)
        c.ev=y['ev']
    for k,u in zip(['labels','centers','pca','originals'],[c.lenc,c.c,c.p,c.originals]):assert dh(u)==z[k],k
    return c,z
def smoke(c,z):
    s=z['s']
    ids=c.mapping[:8192]
    sub=f.encode(c,s,ids)
    idx=f.encode(c,s)
    assert w.fingerprint(idx)==z['hashes']
    rows=c.sorted_inverse[:len(ids)]
    diffs={}
    for k in ['head','mid','far','scale_mid','scale_far','beta_head','beta_aux']:
        diffs[k]=int((sub[k]!=idx[k][rows]).sum())
    assert not any(diffs.values()),diffs
    # Compare native individual full-code affine estimates to actual returned L2 values.
    n,inv=native(c)
    est=Estimator(n,c.mapping,c.zeros,c.c,c.labels,c.n,c.d,'individual')
    q=c.x[ids[:32]]
    hit,dist,_=n.search(q,64)
    xx=c.mapping[hit.flatten()]
    val=est.score(q.repeat_interleave(10,0),xx)[0]
    err=float((val-(1-dist.flatten()/2)).abs().max())
    print('native check',err,diffs)
    assert err<.002
    n.close()
    save('SMOKE_GPU.json',smq_diffs=diffs,rabitq_max_ip_difference=err,n=320)
def native(c):
    n=f.native.Native(c.x[c.mapping],c.c,c.lenc.to(torch.uint32))
    assert torch.equal(n.labels().long(),c.lenc)
    inv={e['name']:e['bytes'] for e in n.inventory() if e['kind']=='index'}
    inv.update(mapping=8*c.n)
    return n,inv
def trial(c,z,par,hw,method,b):
    s=z['s'];x=c.x
    if b==1:
        if method=='SMQ':
            sub=copy.copy(c);sub.layout=2;sub.shape=s;sub.inv=None
            cols=f.stpq.parameters(sub,f.config(s))
        else:
            xv=x[c.mapping]
            if method=='RaBitQ':
                l=c.lenc.to(torch.uint32)
                obj=f.native.Native(xv,None,l,prepare=True)
    stages={}
    with w.Peak() as meter:
        start=clk()
        if b==2:
            if method=='SMQ':
                sub=f.init(f.Context(x,c.c,c.labels),c.inp)
                a=clk()
                w.a.fit(sub)
                b0=clk()
                if method=='SMQ':log,rev=w.select(sub,hw,par,True)
                s=rev['s']
                b1=clk()
                idx=f.encode(sub,s) if s else None
                stages=dict(layout=a-start,pca=b0-a,selector=b1-b0)
            elif method=='RaBitQ':
                m,zz=w.maps(x)
                obj=f.native.Native(x[m],c.c,c.labels[m].to(torch.uint32))
            else:
                sub=f.Context(x,c.c,c.labels)
                v=x[sub.mapping].half()[sub.order]
                ids=sub.mapping[sub.order]
                norm=c.c.square().sum(1)
        elif method=='SMQ':o=f.v.encode(sub,cols,'V5G',True)
        elif method=='RaBitQ':obj.encode(xv,c.c)
        else:v=xv.half()
        end=clk()
    if method=='SMQ':
        if b==1:idx=f.v.layout(sub,'V5G',o,cols)
        else:stages['encode']=end-b1
        assert list(s)==z['s'],s
        assert w.validate(sub,idx,s)
        assert w.fingerprint(idx)==z['hashes']
    if method=='RaBitQ':
        if b==1:obj.finish()
        assert torch.equal(obj.labels().long(),c.lenc)
        obj.close()
    pk=meter.result()
    pk.pop('samples')
    return dict(seconds=end-start,**pk,stages=stages,split=s if method=='SMQ' else None)
def bench(d,c,z):
    w.a.prepare()
    if not (out/'SMOKE_GPU.json').exists():
        assert d==ds[0]
        smoke(c,z)
    par=p.locked(d+'/INPUT')['fold'];hw=p.locked('MODEL')
    for b in [1,2]:
        for r in range(6):
            for k,m in enumerate(['SMQ','RaBitQ','FP16'][::(-1)**r]):
                file=f'{d}/{m}_B{b}_{r}.json'
                if (out/file).exists():continue
                gc.collect();torch.cuda.empty_cache()
                uid=w.check()
                rec=trial(c,z,par,hw,m,b)
                assert w.check()==uid
                print(file,rec['seconds'])
                save(file,dataset=d,method=m,device=uid,window=b,trial=r,order=k,**rec)
if __name__=='__main__':
    mode,d=sys.argv[1:3]
    c,z=prep(d)
    if mode=='gpu':bench(d,c,z)
    else:
        from accuracy import run
        run(d,c,z,mode)
