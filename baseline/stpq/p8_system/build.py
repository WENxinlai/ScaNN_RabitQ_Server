"""Fresh window C workers. Only selector inputs and model are visible here."""
from .engine import *
from baseline.stpq.p7_6_budget.rebuild import snapshot

def state(c,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    return dict(state=path.name,state_hash=snapshot(c,path),centers=selector.digest(c.c),
        labels=selector.digest(c.lenc),mapping=selector.digest(c.mapping),originals=selector.digest(c.originals),
        offsets=selector.digest(c.offsets),pca=selector.digest(c.p))

def peak(meter):
    result=meter.result()
    result['samples']=len(result['samples'])
    return result

def export_native(x,i,d):
    v,z=maps(x)
    n=Export(x[v],2000,False,export=True)
    try:
        assert torch.equal(n.labels().long(),n.export_labels.long())
        cache=CACHE/d/'N.npz'
        np.savez(cache,centers=n.export_centers.cpu().numpy(),labels=n.export_labels.cpu().numpy())
        test=x[v[:32]]
        ids=a.native.query(n,test,v,z,64)
        restored=a.native.Native(x[v],n.export_centers,n.export_labels)
        try:
            alt=a.native.query(restored,test,v,z,64)
            ok=(ids==alt).all(1)
            assert torch.equal(x[ids[~ok]],x[alt[~ok]])
        finally:restored.close()
        return dict(labels=selector.digest(n.labels().long()),centers=selector.digest(n.export_centers),
                    sha=sha(cache),roundtrip_id_mismatch=int((~ok).sum()))
    finally:n.close()

def profile(x,i,hw,fold,sphere,frac=1.):
    gc.collect();torch.cuda.empty_cache()
    c,info=partition(x,i,sphere,True,frac)
    info.update(ntrain=int(len(c.mapping)*frac) if sphere else 512000)
    if frac!=1.:return info
    start=sync_time();a.fit(c);info['pca_s']=sync_time()-start
    t=sync_time();idx,z=auto(c,hw,fold);total=sync_time()-t
    info.update(selection_s=z['seconds'],encoding_with_dispatch_s=total-z['seconds'],split=z['decision']['s'])
    return info

def trial(d,j,x,i,hw,fold):
    name=d+f'/BUILD_{j}'
    if (OUT/(name+'.json')).exists():return locked(name)
    rows=[]
    for way in ('NQF','QFN','FNQ')[j%3]:
        gc.collect();torch.cuda.empty_cache();uuid=check()
        with Peak() as meter:
            t=sync_time()
            idx,c,z=build(x,i,hw,fold,way)
            seconds=sync_time()-t
        row=dict(path=way,seconds=seconds,peak=peak(meter),ready=idx is not None,order=len(rows))
        if way=='N':
            row.update(labels=selector.digest(idx.labels().long()),inventory={v['name']:v['bytes'] for v in idx.inventory() if v['kind']=='index'})
            row['inventory']['mapping']=8*len(x)
            idx.close()
        else:
            s=z['decision']['s']
            row.update(s=s,selection=z,inventory=validate(c,idx,s))
            if j:
                row.update(state(c,CACHE/d/f'{way}_{j}.npz'))
                if idx:row['hashes']=fingerprint(idx)
                if way=='F':
                    prior=selector.prior.run(c,120,hw,fold,'B')
                    row['single']=prior['decision'];row['single_s']=prior['seconds']
                    t=sync_time();row['shadow']=risk(z);row['shadow_flag_s']=sync_time()-t
        row['bytes']=sum(row['inventory'].values()) if row['ready'] else None
        cap=i['meta']['cap_bytes']
        row['budget_ok']=row['ready'] and (row['bytes']==cap if way=='N' else row['bytes']<=(cap if z['tier']==1 else 6*cap//5))
        rows.append(row)
        del idx,c,z
        check()
        print(d,j,way,seconds,row.get('s'),row['budget_ok'],flush=True)
    seal(name,dict(uuid=uuid,time=time.time(),trial=j,base=i['base_hash'],rows=rows))
    return locked(name)

def run(d):
    cfg,hw=prepare(d)
    i=cfg['input'];fold=cfg['fold']
    assert locked(d+'/REPRODUCTION')['bytes']<=i['meta']['cap_bytes']*6//5
    x,reads=base(d,i)
    (CACHE/d).mkdir(exist_ok=True,parents=True)
    if not (OUT/d/'NATIVE.json').exists():seal(d+'/NATIVE',export_native(x,i,d))
    for j in range(6):trial(d,j,x,i,hw,fold)
    seal(d+'/PROFILE',dict(uuid=check(),Q=profile(x,i,hw,fold,False),
        F=profile(x,i,hw,fold,True),matched=profile(x,i,hw,fold,True,512000/i['meta']['nonzero_n']),
        reads=sorted(reads),end=time.time()))
if __name__=='__main__':run(sys.argv[1])
