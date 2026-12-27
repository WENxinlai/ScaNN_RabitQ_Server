"""Base-only construction workers. The evaluator lives in a separate process."""
from .core import *
from .review import select
from baseline.stpq.p8_system import engine as eng
from baseline.stpq.p8_system.engine import a,torch,check,trainer,maps,selector,validate,fingerprint,Peak,gc
from baseline.stpq.p8_system.build import state,peak
import inspect,types

def seeded_fit():
    # Reuse the frozen trainer without global RNG mutation or a floating fraction floor.
    src=inspect.getsource(trainer.fit)
    for before,after in [('batch=4096)','batch=4096,seed=100)'),('manual_seed(100)','manual_seed(seed)'),
                         ('ntrain=int(len(x)*frac)','ntrain=len(x) if frac==1 else 512000'),('seed=100,frac','seed=seed,frac')]:
        assert src.count(before)==1
        src=src.replace(before,after)
    ns=vars(trainer).copy()
    exec(compile(src,'<P8.5 frozen b3 with seed and count>','exec'),ns)
    return ns['fit']
fit=seeded_fit()

def partition(x,i,mode,seed):
    t=sync_time()
    v,_=maps(x);xx=x[v]
    frac=1. if mode=='X' else 512000/len(v)
    result=fit(xx,old8.B3,frac,False,8192,seed)
    meta=result['metadata']
    labels=torch.zeros(len(x),device=x.device,dtype=torch.long)
    labels[v]=result['labels']
    centers=result['centers']
    del result,xx
    t1=sync_time()
    c=a.init(a.Context(x,centers,labels),i)
    t2=sync_time()
    assert meta['n_train']==(len(v) if mode=='X' else 512000)
    return c,dict(meta['times'],partition_s=t2-t,stable_s=t2-t1,ntrain=meta['n_train'],
                  initial=ah(np.array(meta['initial_ids'])),seed=seed)

def start(d):
    lock=locked('LOCK')
    assert sha(path(d+'/INPUT'))==lock['inputs'][d]['config']
    assert sha(path('MODEL'))==lock['model']
    assert read(OUT/d/'DEVICE.json')['uuid']==check()
    for name in ['review.py','worker.py']:
        assert sha(CODE/name)==lock['codes'][name]
    a.prepare();trainer.extension()
    cfg=locked(d+'/INPUT')
    return cfg['input'],cfg['fold'],locked('MODEL')

def load(d,i):
    # Bind only this process's input guard to the new results and cache roots.
    eng.OUT=OUT;eng.CACHE=CACHE
    (CACHE/d).mkdir(parents=True,exist_ok=True)
    return eng.base(d,i)

def dev(d):
    i,p,hw=start(d);x,reads=load(d,i)
    summary={}
    for j in range(3):
        for mode in ('XY' if j!=1 else 'YX'):
            key=d+f'/DEV_{mode}_{j}'
            if not path(key).exists():
                gc.collect();torch.cuda.empty_cache();check()
                c,part=partition(x,i,mode,100)
                rec=dict(part=part,labels=selector.digest(c.lenc),centers=selector.digest(c.c))
                if j==0:
                    t=sync_time();a.fit(c);rec['pca_s']=sync_time()-t
                    log,review=select(c,hw,p,True,True)
                    rec.update(log=log,review=review,**state(c,CACHE/d/f'DEV_{mode}.npz'))
                    validate(c,None,None)
                rec['peak']=torch.cuda.max_memory_allocated()
                del c
                seal(key,rec)
            r=locked(key)
            if not j:summary[mode]=dict(r,parts=[])
            summary[mode]['parts'].append(r['part']['partition_s'])
            print(d,mode,j,r['part']['partition_s'],summary[mode]['review']['status'],summary[mode]['review']['s'])
            assert summary[mode]['labels']==r['labels']
    assert summary['X']['part']['initial']==summary['Y']['part']['initial']
    if not path(d+'/DEV').exists():seal(d+'/DEV',dict(summary,reads=sorted(reads),uuid=check()))

def build_one(x,i,p,hw,mode,seed,review):
    c,part=partition(x,i,mode,seed)
    t=sync_time();a.fit(c);part['pca_s']=sync_time()-t
    log,rv=select(c,hw,p,review)
    s=rv['s'];t=sync_time()
    idx=a.encode(c,s) if s else None
    part['encoding_s']=sync_time()-t
    return idx,c,dict(part=part,log=log,review=rv,s=s)

def build(d):
    i,p,hw=start(d);version=locked('DECISION_LOCK')
    x,reads=load(d,i)
    same=version['mode']=='X' and not version['review']
    for j,seed in enumerate([100]+SEEDS):
        key=d+f'/BUILD_{j}'
        if path(key).exists():locked(key);continue
        rows=[]
        for tag in ('NFP','FPN','PNF')[j%3]:
            if tag=='F' and same:continue
            gc.collect();torch.cuda.empty_cache()
            uid=check()
            with Peak() as meter:
                t=sync_time()
                if tag=='N':
                    idx,c,_=eng.build(x,i,hw,p,'N');r={}
                else:
                    mode=version['mode'] if tag=='P' else 'X'
                    idx,c,r=build_one(x,i,p,hw,mode,seed,tag=='P' and version['review'])
                elapsed=sync_time()-t
            r.update(seconds=elapsed,peak=peak(meter),path=tag,ready=idx is not None)
            if tag=='N':
                r.update(labels=selector.digest(idx.labels().long()),inventory={v['name']:v['bytes'] for v in idx.inventory() if v['kind']=='index'})
                r['inventory']['mapping']=8*len(x)
                idx.close()
            else:
                r.update(inventory=validate(c,idx,r['s']),labels=selector.digest(c.lenc),centers=selector.digest(c.c),pca=selector.digest(c.p))
                if j and tag=='P':
                    r.update(state(c,CACHE/d/f'P_{j}.npz'))
                    if idx:r.update(hashes=fingerprint(idx))
                    del idx
                    idx=None
                    r['single']=selector.prior.run(c,120,hw,p,'B')['decision']
            r['bytes']=sum(r['inventory'].values()) if r['ready'] else None
            rows.append(r)
            del idx,c
            print(d,j,tag,elapsed,r.get('s'),flush=True)
            check()
        seal(key,dict(rows=rows,uuid=uid,seed=seed,time=time.time(),reads=sorted(reads),alias_F=same,
                      version=sha(path('DECISION_LOCK'))))
if __name__=='__main__':{'dev':dev,'build':build}[sys.argv[2]](sys.argv[1])
