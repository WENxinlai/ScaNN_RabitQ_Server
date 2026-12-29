"""Formal synchronized windows. Checks and state comparisons follow synchronization."""
from .combo import *
from .gate import frozen,ids_ok

def make(x,i,p,hw,seed,method,opt,fixed=None):
    if fixed is None:
        c,part=w.partition(x,i,'Y',seed)
    else:
        t=sync_time()
        c=a.init(a.Context(x,fixed.c,fixed.labels),i)
        part=dict(layout_s=sync_time()-t)
    t=sync_time();a.fit(c);part['pca_s']=sync_time()-t
    t=sync_time();log=select(c,p,hw,method);part['select_s']=sync_time()-t
    s=log['decision']['s']
    t=sync_time();idx=encode(c,s,opt) if s else None
    part['encoding_s']=sync_time()-t
    return idx,c,dict(s=s,part=part,log=log)

def trial(d,window,j,k,name,paths,x,i,params,hw,fixed):
    slot=max(1,j) if window=='B3' and j<6 else 1
    seed=99+slot
    native=name=='N'
    old=ref.locked(d+f'/P_{slot}')
    if not native:method,opt=paths[name]
    if window=='B1':
        if native:
            xv=x[fixed.mapping]
            lab=fixed.lenc.to(torch.uint32)
            idx=a.native.Native(xv,None,lab,prepare=True)
        else:
            c,cols=context(fixed,old['s'])
            fn=shared_encoder() if opt else v.encode
    rec={}
    with w.Peak() as meter:
        t=sync_time()
        if window=='B1':
            if native:idx.encode(xv,fixed.c)
            else:raw=fn(c,cols,'V5G',True)
        elif native:
            if window=='B2':
                mapping,zeros=w.maps(x)
                idx=a.native.Native(x[mapping],fixed.c,fixed.labels[mapping].to(torch.uint32))
            else:idx,native_maps,_=w.eng.build(x,i,hw,params,'N')
        else:
            idx,c,rec=make(x,i,params,hw,seed,method,opt,fixed if window=='B2' else None)
        duration=sync_time()-t
    peak=archive.peak(meter)
    if native:
        if window=='B1':idx.finish()
        try:
            labels=idx.labels().long()
            checks=dict(labels=window=='B3' or torch.equal(labels,fixed.lenc))
            rec.update(labels=digest(labels))
            inv={r['name']:r['bytes'] for r in idx.inventory() if r['kind']=='index'}
            inv['mapping']=8*len(x)
        finally:idx.close()
    else:
        if window=='B1':
            idx=v.layout(c,'V5G',raw,cols)
            rec['s']=c.shape
        assert idx is not None
        inv=w.validate(c,idx,rec['s'])
        fields=w.fingerprint(idx)
        state=archive.identity(c)
        checks=dict(split=list(rec['s'])==old['s'],state=all(old[key]==val for key,val in state.items()),
                    fields=fields==old['hashes'],bytes=sum(inv.values())==old['bytes'])
        rec.update(state,hashes=fields)
    return dict(dataset=d,window=window,j=j,order=k,method=name,seconds=duration,
                seed=137 if native and window=='B3' else seed,peak=peak,inventory=inv,checks=checks,
                bytes=sum(inv.values()),valid=all(checks.values()),**rec)

def main(d):
    paths=frozen();ids_ok()
    x,i,params,hw=setup(d)
    uid=w.check()
    fixed=snapshot(d,1,x,i)
    for win,opts in [('B1',['A0','A2','N']),('B2',['A0','A1','A1B','A2','A4','N']),('B3',['A0','A4','N'])]:
        if win=='B3':del fixed;fixed=None
        order=[];seen=[]
        for m in opts:
            if m in paths and paths[m] not in seen:
                order.append(m);seen.append(paths[m])
        for j in range(7):
            for k,m in enumerate(order[::1 if j%2 else -1]):
                key=d+f'/{win}_{j}_{m}'
                if done(key):continue
                release()
                try:
                    result=trial(d,win,j,k,m,paths,x,i,params,hw,fixed)
                    assert w.check()==uid
                except torch.cuda.OutOfMemoryError as err:
                    result=dict(dataset=d,window=win,j=j,order=k,method=m,valid=False,oom=str(err))
                seal(key,dict(result,uid=uid))
                print(key,result.get('seconds'),result['valid'],flush=True)
if __name__=='__main__':main(sys.argv[1])
