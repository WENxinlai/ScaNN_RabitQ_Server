from .engine import *
def run(d):
    cfg,hw=prepare(d)
    i=cfg['input'];x,reads=base(d,i)
    c=original(x,i)
    idx,z=auto(c,hw,cfg['fold'])
    s=z['decision']['s'];inv=validate(c,idx,s)
    assert idx
    q=x[c.mapping[:17]]
    ids=a.api.search(idx,q,64,128,i['L'],i['mode'])[0]
    assert ids.shape==(17,10) and ((ids>=0)&(ids<len(x))).all()
    result=dict(uuid=check(),s=s,bytes=sum(inv.values()),inventory=inv,selection=z,
                hashes=fingerprint(idx),base_only=sorted(reads),sample_top10=selector.digest(ids))
    del idx,c
    if d=='DEEP256':
        xb=x[:8201].clone();xb[2]=0;xb[3:1028]=xb[1]
        part,meta=partition(xb,i,True,True)
        validate(part,None,None)
        assert len(part.zeros)==1 and len(part.originals)==8200
        result['synthetic']=dict(empty=int((part.offsets.diff()==0).sum()),largest=int(part.offsets.diff().max()),rows=len(xb))
    check()
    seal(d+'/REPRODUCTION',result)

if __name__=='__main__':run(sys.argv[1])
