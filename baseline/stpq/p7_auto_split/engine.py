from .common import *
import torch,copy
from baseline.stpq.p6_3bc_fused import backend as v
from baseline.stpq.p6_build_profile.data import Context,inventory,gpu
from baseline.stpq.p5_lite import calibrate as old
from baseline.stpq.p4_mode_a import api
from baseline.stpq.p6_build_profile import native,stpq
v.cuda.CACHE=CACHE
v.tuning=lambda:{}
def init(c,inp):
    c.inp=inp;c.meta=inp['meta'];c.ds='GIST' if inp['mode']==2 else 'PACKED'
    c.inverse=torch.full((c.n,),-1,device='cuda',dtype=torch.long)
    c.inverse[c.mapping]=torch.arange(len(c.mapping),device='cuda')
    c.sorted_inverse=torch.empty_like(c.order);c.sorted_inverse[c.order]=torch.arange(len(c.order),device='cuda')
    c.originals=c.mapping[c.order];c.offset_cpu=c.offsets.cpu().numpy()
    return c
def base(ds,guard=True):
    i=locked(ds+'/BASE');allowed={str(Path(i[k]).resolve()) for k in ['base','base_ids','partition','pca'] if k in i}
    a=[]
    def watch(e,args):
        if e!='open' or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0])).absolute()
        if not str(args[1]).startswith('r'):return
        if p.suffix in ['.npy','.npz','.fvecs','.bin','.pt'] and not p.is_relative_to(CACHE):
            assert str(p.resolve()) in allowed,p
            a.append(str(p))
        if p.is_relative_to(ROOT/'V100') and not (p.is_relative_to(OUT/ds) or p==OUT/'DEVICE_MODEL.json' or p==OUT/'DEVICE_MODEL.sha256'):raise PermissionError(p)
    if guard:sys.addaudithook(watch)
    raw=np.load(i['base'],mmap_mode='r')
    if 'base_ids' in i:
        ids=np.load(i['base_ids']);assert ah(ids)==i['base_ids_hash']
        x=torch.empty((len(ids),raw.shape[1]),device='cuda')
        for j in range(0,len(ids),32768):x[j:j+32768]=torch.nn.functional.normalize(gpu(raw[ids[j:j+32768]]),dim=1)
    else:x=gpu(raw)
    assert ah(x.cpu().numpy())==i['base_hash']
    for k in ['partition','pca']:assert sha(i[k])==i[k+'_sha256']
    with np.load(i['partition']) as z:ctx=Context(x,gpu(z['centers']),gpu(z['labels']).long())
    with np.load(i['pca']) as z:ctx.p=gpu(z['p']);ctx.ev=z['eigenvalues'].astype(float)
    assert len(ctx.mapping)==i['meta']['nonzero_n']
    if guard:dump(OUT/ds/'ACCESS.json',dict(pid=os.getpid(),time=time.time(),opened=a,allowed=sorted(allowed)))
    return init(ctx,i)
def encode(ctx,s,ids=None):
    c=copy.copy(ctx)
    if ids is not None:
        c.mapping=ids;c.lenc=c.labels[ids].contiguous()
        c.order=torch.arange(len(ids),device='cuda')
    c.layout=2;c.shape=s;c.inv=None
    cols=stpq.parameters(c,config(s))
    o=v.encode(c,cols,'V5G',ids is None)
    idx=v.layout(c,'V5G',o,cols)
    idx['backend']='packed'
    if ids is not None:idx['originals']=ids.int()
    else:assert sum(inventory(idx).values())==resident(c.meta,s),inventory(idx)
    return idx
def features(s,b,d,tc,r,l,scans,reuse):
    h,m,t=s
    return [1,b*d*d/1e9,b*d*2000/1e9,b*tc/1e6,b*scans*h/1e9,b*scans*l/1e9,b*tc*l/1e6,b*r*np.log2(tc)/1e6,b*r*m/1e9,b*r*t/1e9,b*scans*h/1e9/max(1,reuse)]
