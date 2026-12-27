"""Build-only module. Never import the formal test loader here."""
from .common import *
import gc,torch
from baseline.stpq.p7_6_budget import gpu as a, selector
from baseline.stpq.p7_6_budget.adapter import candidate
from baseline.spherical_cuda_p3b import trainer
from baseline.stpq.p6_build_profile.data import maps
from baseline.stpq.fixed_cuvs_partition.native import Native as Export
from baseline.stpq.p6_build_profile.instrument import Peak
from baseline.stpq.p7_auto_split.common import check

def prepare(d):
    assert locked('EXPERIMENT_LOCK')['approved']
    assert read(OUT/d/'DEVICE.json')['uuid']==check()
    a.prepare();trainer.extension()
    return locked(d+'/INPUT'),locked('MODEL')

def base(d,i,guard=True):
    files={Path(i[k]).resolve() for k in ('base','base_ids','partition','pca') if k in i}
    reads=set()
    if guard:
        def hook(e,args):
            if e!='open' or not isinstance(args[0],(str,bytes)) or not str(args[1]).startswith('r'):return
            f=Path(os.fsdecode(args[0])).absolute()
            if f.suffix in ('.pt','.npy','.npz','.bin','.fvecs'):
                if f.resolve() not in files and not f.is_relative_to(CACHE):raise PermissionError(f)
                reads.add(str(f))
            if f.is_relative_to(ROOT/'V100') and not f.is_relative_to(OUT):raise PermissionError(f)
        sys.addaudithook(hook)
    raw=np.load(i['base'],mmap_mode='r')
    if 'base_ids' in i:
        ids=np.load(i['base_ids']);assert ah(ids)==i['base_ids_hash']
        x=torch.empty((len(ids),raw.shape[1]),device='cuda')
        for j in range(0,len(ids),32768):
            x[j:j+32768]=torch.nn.functional.normalize(a.gpu(raw[ids[j:j+32768]]),dim=1)
    else:x=a.gpu(raw)
    assert ah(x.cpu().numpy())==i['base_hash']
    assert torch.isfinite(x).all() and int((x.square().sum(1)>0).sum())==i['meta']['nonzero_n']
    return x,reads

def original(x,i):
    with np.load(i['partition']) as z:c=a.Context(x,a.gpu(z['centers']),a.gpu(z['labels']).long())
    with np.load(i['pca']) as z:c.p=a.gpu(z['p']);c.ev=z['eigenvalues'].astype(float)
    return a.init(c,i)

def partition(x,i,sphere=True,profile=False,frac=1.):
    ts=sync_time() if profile else None
    valid,zeros=maps(x)
    xx=x[valid]
    if sphere:
        result=trainer.fit(xx,B3,frac,profile,8192)
        centers,l=result['centers'],result['labels']
        detail=dict(result['metadata']['times'],**{'events':result.get('profile')})
        if profile:
            assert torch.equal(torch.bincount(l,minlength=2000),result['offsets'].diff())
            assert torch.equal(result['order'].sort().values,torch.arange(len(l),device=x.device))
            assert (centers.norm(dim=1)-1).abs().max()<.002
        del result
    else:
        centers,l,detail=a.native.partition(xx,profile)
    del xx
    labels=torch.zeros(len(x),device=x.device,dtype=torch.long);labels[valid]=l
    t=sync_time() if profile else None
    c=a.init(a.Context(x,centers,labels),i)
    if profile:detail.update(partition_outer_s=t-ts,stable_layout_s=sync_time()-t)
    return c,detail

def auto(c,hw,p,version='V2'):
    cap=c.meta['cap_bytes']
    return candidate(c,hw,p,cap,cap*6//5,version=version)

def build(x,i,hw,p,path='F'):
    if path=='N':
        v,z=maps(x)
        return a.native.Native(x[v]),(v,z),None
    if path not in ('F','Q','P75'):raise ValueError(path)
    c,_=partition(x,i,path=='F')
    a.fit(c)
    idx,log=auto(c,hw,p,'V0' if path=='P75' else 'V2')
    return idx,c,log

def fingerprint(i):
    return {k:selector.digest(v) for k,v in i.items() if torch.is_tensor(v)}

def validate(c,idx,s):
    nz=c.mapping
    assert int(c.offsets[-1])==len(nz) and c.offsets[0]==0 and (c.offsets.diff()>=0).all()
    assert torch.equal(c.originals.sort().values,nz)
    assert torch.equal(c.labels[c.originals],torch.arange(len(c.c),device='cuda').repeat_interleave(c.offsets.diff()))
    assert torch.isfinite(c.c).all() and (not hasattr(c,'ev') or np.isfinite(c.ev).all())
    if idx is None:return {}
    assert all(torch.isfinite(v).all() for v in idx.values() if torch.is_tensor(v) and v.is_floating_point())
    inv=a.inventory(idx)
    assert sum(inv.values())==resident(c.meta,s)
    return inv
