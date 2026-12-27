"""Bound host allocations during input upload, outside all measurement windows."""
import ctypes,sys,os
lib=ctypes.CDLL(None)
assert lib.prctl(41,1,0,0,0)==0  # PR_SET_THP_DISABLE, current worker only
from .core import *
from . import worker as w
def stream(d,i,guard=True):
    reads=set();allowed={Path(i[k]).resolve() for k in ('base','base_ids') if k in i}
    if guard:
        def watch(event,args):
            if event!='open' or not isinstance(args[0],(str,bytes)) or not str(args[1]).startswith('r'):return
            fn=Path(os.fsdecode(args[0])).absolute()
            if fn.suffix in ('.pt','.npy','.npz','.bin','.fvecs'):
                if fn.resolve() not in allowed and not fn.is_relative_to(CACHE):raise PermissionError(fn)
                reads.add(str(fn))
            if fn.is_relative_to(ROOT/'V100') and not fn.is_relative_to(OUT):raise PermissionError(fn)
        sys.addaudithook(watch)
    src=np.load(i['base'],mmap_mode='r')
    ids=np.load(i['base_ids']) if 'base_ids' in i else None
    if ids is not None:assert ah(ids)==i['base_ids_hash']
    x=w.torch.empty((i['meta']['n'],i['meta']['d']),device='cuda',dtype=w.torch.float32)
    checksum=hashlib.sha256()
    for j in range(0,len(x),4096):
        sl=slice(j,j+4096)
        u=w.a.gpu(src[sl] if ids is None else src[ids[sl]])
        if ids is not None:u=w.torch.nn.functional.normalize(u,dim=1)
        x[sl]=u
        checksum.update(x[sl].cpu().numpy().view(np.uint8))
    assert checksum.hexdigest()==i['base_hash']
    assert w.torch.isfinite(x).all() and int((x.square().sum(1)>0).sum())==i['meta']['nonzero_n']
    print('Verified stream',d,checksum.hexdigest(),flush=True)
    return x,reads
if __name__=='__main__':
    d,stage=sys.argv[1:]
    for name,h in locked('IO_LOCK')['code'].items():assert sha(CODE/name)==h
    w.eng.base=stream
    if stage=='build':w.build(d)
    else:
        from .evaluate import main
        main(d)
