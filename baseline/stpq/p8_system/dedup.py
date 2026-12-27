"""Static cross-set detection. Top10 is followed by an explicit FP32 witness check."""
from .engine import *
from baseline.stpq.p7_auto_split.formal import query
from baseline.stpq.p6_build_profile.instrument import Peak
from .build import peak

def rates(flags,truth):
    fp=int((flags&~truth).sum());tp=int((flags&truth).sum());n=int(truth.sum())
    def wilson(k,m):
        if not m:return None
        z=1.95996398454;p=k/m;den=1+z*z/m
        a=p+z*z/(2*m);b=z*np.sqrt((p*(1-p)+z*z/(4*m))/m)
        return [(a-b)/den,(a+b)/den]
    return dict(tp=tp,fp=fp,fn=n-tp,tn=len(flags)-n-fp,positive=n,precision=tp/(fp+tp) if fp+tp else None,
        recall=tp/n if n else None,precision_ci=wilson(tp,fp+tp),recall_ci=wilson(tp,n))

def ok(row,target):
    return (row['precision'] or 0)>=.999 and (row['recall'] or 0)>=target

def source(d):
    if d=='COHERE':
        path=ROOT/'.cache/e2e_final/stage1/COHERE'
        raw=path/'source_prefix.fbin'
        a=np.memmap(raw,mode='r',dtype=np.float32,shape=(1030000,768),offset=8)
        ids=np.load(path/'source_ids.npz')
        s,v,q=[ids[k] for k in ('base','validation','test')]
        tau=[.925,.95];label='COHERE_FIXED'
    else:
        assert d=='LAION_S100'  # GPU affinity and frozen fold only
        raw=ROOT/'LAION/img_emb_0.npy'
        a=np.load(raw,mmap_mode='r')
        s=np.arange(990448);q=np.arange(990448,1000448);v=q
        tau=[.9];label='LAION_ORIGINAL_SEQUENCE'
    assert not np.intersect1d(s,np.union1d(v,q)).size
    return a,s,v,q,tau,label,raw

def norm(host):
    return torch.nn.functional.normalize(torch.from_numpy(host).cuda().float(),dim=1)

def exact(x,q):
    best=[]
    for b in norm(q).split(512):
        vals=torch.stack([(b@block.T).amax(1) for block in x.split(32768)],1)
        best.append(vals.amax(1).cpu().numpy())
    return np.concatenate(best)

class Workflow:
    def __init__(self,method,host,i,hw,p):
        self.method=method
        self.x=norm(host)
        idx,c,z=build(self.x,i,hw,p,method)
        self.idx=idx
        self.s=z['decision']['s'] if z else None
        self.tier=z['tier'] if z else None
        if not idx:return
        if method=='N':
            self.maps=c
            self.resident=sum(t['bytes'] for t in idx.inventory() if t['kind']=='index')+8*len(host)
        else:
            self.mode=i['mode'];self.L=i['L']
            self.resident=sum(a.inventory(idx).values())

    def execute(self,host,tc,r,tau,offset=0):
        q=norm(host)
        if self.method=='N':ids=a.native.query(self.idx,q,*self.maps,tc)
        else:ids=a.api.search(self.idx,q,tc,r,self.L,self.mode)[0]
        dot=(self.x[ids.clamp_min(0)]*q[:,None,:]).sum(-1)
        flags=dot.masked_fill(ids<0,-torch.inf).amax(1)>=tau
        retained=torch.where(~flags)[0]+offset
        return flags.cpu().numpy(),retained.cpu().numpy()

    def close(self):
        if self.idx is not None and self.method=='N':self.idx.close()
        self.idx=None

def warm_window(w,host,tc,r,tau,pieces):
    starts=sync_time();outputs=[w.execute(host[j:k],tc,r,tau,j) for j,k in pieces]
    elapsed=sync_time()-starts
    return elapsed,np.concatenate([z[0] for z in outputs]),sum(z[0].nbytes+z[1].nbytes for z in outputs)

def run(d):
    locked('SELECTOR_LOCK')
    cfg,hw=prepare(d);i=cfg['input'];fold=cfg['fold']
    raw,s,v,q,taus,label,path=source(d)
    name=d+'/DEDUP'
    stamp=dict(dataset=label,raw=str(path),source_hash=sha(path),base_ids=ah(s),test_ids=ah(q),validation_ids=ah(v),
        calibration='validation' if d=='COHERE' else 'test-observed',tau=taus,GT='exhaustive FP32 cosine >= tau',
        base_rows=len(s),base_host_bytes=len(s)*raw.shape[1]*raw.itemsize,fp32_verification_gpu_bytes=len(s)*raw.shape[1]*4,
        cross_id_intersection=0,stream=[100,1000,8900])
    host=raw[s]
    def create(method):return Workflow(method,host,i,hw,fold)
    if not (OUT/(name+'_PLAN.json')).exists():
        grid=[]
        for method in ['F','N']:
            check();w=create(method)
            if not w.idx:
                grid.append(dict(method=method,reject=True));del w;continue
            val=raw[v];gt=exact(w.x,val)
            for size in (100,1000,10000):
                for tc,r in points(i) if method=='F' else [(t,0) for t in TCS]:
                    for tau in taus:
                        parts=[(0,size)]
                        dur,flags,_=warm_window(w,val,tc,r,tau,parts)
                        grid.append(dict(method=method,batch=size,C=tc,R=r,tau=tau,s=w.s,bytes=w.resident,
                            seconds=dur,**rates(flags,gt[:size]>=tau)))
            w.close();del w;check()
        requests=[]
        for n in (100,1000,10000):
            for tau in taus:
                for target in (.95,.99):
                    pts={}
                    for method in ('F','N'):
                        eligible=[r for r in grid if not r.get('reject') and r['method']==method and r['batch']==n and r['tau']==tau and ok(r,target)]
                        pts[method]=min(eligible,key=lambda r:(r['seconds'],r['C'],r['R']),default=None)
                    requests.append(dict(batch=n,tau=tau,target=target,points=pts))
        seal(name+'_PLAN',dict(time=time.time(),stamp=stamp,grid=grid,requests=requests))
    plan=locked(name+'_PLAN')
    assert plan['stamp']==stamp
    test=raw[q];truth=exact(norm(host),test)
    records=[]
    # One new cold build per distinct method, batch, threshold and operating point each round.
    jobs=sorted({(m,p['batch'],p['tau'],p['C'],p['R']) for row in plan['requests'] for m,p in row['points'].items() if p})
    for j in range(6):
        part=name+f'_{j}'
        if (OUT/(part+'.json')).exists():
            records.extend(locked(part)['rows']);continue
        rows=[]
        for method,n,tau,tc,r in jobs[::1 if j%2 else -1]:
            gc.collect();torch.cuda.empty_cache();check()
            with Peak() as meter:
                t=sync_time();w=create(method)
                if w.idx:flags,keep=w.execute(test[:n],tc,r,tau)
                cold=sync_time()-t
            row=dict(method=method,batch=n,tau=tau,C=tc,R=r,trial=j,cold=cold,s=w.s,tier=w.tier,
                     ready=bool(w.idx),peak=peak(meter),host_query_bytes=test[:n].nbytes)
            if w.idx:
                hot,f2,bytes_out=warm_window(w,test,tc,r,tau,[(0,n)])
                row.update(hot=hot,hot_out_bytes=bytes_out,cold_in_bytes=host.nbytes+test[:n].nbytes,
                    verification_extra_transfer_after_upload=0,index_bytes=w.resident,total_index_and_vectors=w.resident+w.x.numel()*4,
                    flags_hash=ah(flags),hot_metrics=rates(f2,truth[:n]>=tau),**rates(flags,truth[:n]>=tau))
                if n==10000:
                    sec,f3,nbytes=warm_window(w,test,tc,r,tau,[(0,100),(100,1100),(1100,10000)])
                    row.update(stream_s=sec,stream_output_bytes=nbytes,stream_metrics=rates(f3,truth>=tau))
            rows.append(row);w.close();del w;check()
        seal(part,dict(rows=rows,time=time.time(),uuid=check()))
        records.extend(rows);print(label,j,len(rows),flush=True)
    seal(name,dict(stamp=stamp,rows=records,gt_hash=ah(truth)))
if __name__=='__main__':run(sys.argv[1])
