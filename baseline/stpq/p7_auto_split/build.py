"""Fresh window C. The benchmark parent has no test data. Validation child only receives a finished index."""
from .model import *
from baseline.stpq.p6_build_profile.data import maps
from baseline.stpq.p6_build_profile.instrument import Peak
import gc,torch.multiprocessing as mp
def validator(ds,idx,points,dest):
    from .formal import test
    configure()
    q,g=test(ds)
    results=[]
    for p in points:
        ids=api.search(idx,q,p['C'],p['R'],LK[ds],2 if ds=='GIST' else 0)[0]
        results.append(dict(target=p['target'],C=p['C'],R=p['R'],recall=int(v.overlap(ids,g[:,:10]).sum())/(len(q)*10)))
    dump(dest,results)
def validate(ds,idx,dec,dest):
    proc=mp.get_context('spawn').Process(target=validator,args=(ds,idx,dec['points'],dest))
    proc.start();proc.join()
    if proc.exitcode:raise RuntimeError(('Independent QA failed',proc.exitcode))
def fresh(x,i,pct,hw,way,s):
    mp0,zeros=maps(x);xx=x[mp0]
    if way=='cuVS':
        obj=native.Native(xx)
        return obj,None,None,(mp0,zeros)
    cent,ll,_=native.partition(xx)
    labels=torch.zeros(len(x),device='cuda',dtype=torch.long);labels[mp0]=ll
    c=init(Context(x,cent,labels),i)
    j=c.mapping[np.random.default_rng(100).choice(len(c.mapping),100000,replace=False)]
    z=(x[j]-c.c[c.labels[j]]).double()
    ev,p=torch.linalg.eigh(z.T@z/len(z));c.p=p.flip(1).float()
    diag=None
    if way=='auto':
        c.ev=ev.flip(0).cpu().numpy()
        diag=select(c,pct,hw)[0]
        s=diag['joint']['s']
        if s is None:return None,c,diag,None
    idx=encode(c,s)
    return idx,c,diag,None
def run(ds):
    dev=check();dir=OUT/ds
    api.extension('fp16');old.extension();hw=locked('DEVICE_MODEL')
    path=dir/'BUILD.json'
    done=read(path) if path.exists() else []
    # Only the base tensor survives into the benchmark.
    initial=base(ds);x=initial.x;i=initial.inp;del initial
    for pct in [100,120]:
        for j in range(6):
            if any(z['trial']==j and z['budget']==pct for z in done):continue
            rec=[];s=None
            for way in [['cuVS','auto','manual'],['auto','manual','cuVS'],['auto','cuVS','manual']][j%3]:
                if way=='manual' and s is None:continue
                gc.collect();torch.cuda.empty_cache();check()
                with Peak() as peak:
                    t=sync_time();idx,c,z,maps0=fresh(x,i,pct,hw,way,s);elapsed=sync_time()-t
                mem=peak.result();mem['samples']=len(mem['samples'])
                row=dict(way=way,seconds=elapsed,peak=mem,ready=idx is not None)
                if way=='cuVS':
                    row.update(labels=ah(idx.labels().cpu().numpy()),resident=sum(r['bytes'] for r in idx.inventory() if r['kind']=='index')+8*len(x))
                    idx.close()
                else:
                    if way=='auto':
                        s=z['joint']['s']
                        row.update(calibration=z['seconds'],decision=z['joint'])
                    row.update(s=s,labels=ah(c.labels[c.mapping].int().cpu().numpy()),centers=ah(c.c.cpu().numpy()),pca=ah(c.p.cpu().numpy()))
                    if idx is not None:
                        row.update(resident=sum(inventory(idx).values()),hashes={k:ah(vv.cpu().numpy()) for k,vv in idx.items() if torch.is_tensor(vv)})
                        assert row['resident']<=i['meta']['cap_bytes']*pct//100
                        if way=='auto' and j:
                            validate(ds,idx,z['joint'],dir/f'QA_{pct}_{j}.json')
                del idx,c,z,maps0
                rec.append(row);check()
            done.append(dict(uuid=dev,budget=pct,trial=j,paths=rec))
            dump(path,done)
            print(ds,pct,j,[(p['way'],p['seconds']) for p in rec])
    dump(dir/'build.done',dict(time=time.time()))
if __name__=='__main__':run(sys.argv[1])
