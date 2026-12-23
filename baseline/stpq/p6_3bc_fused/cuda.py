from .common import *
import torch,ctypes as ct
from functools import lru_cache
P=ct.c_void_p
I=ct.c_int
class Args(ct.Structure):
    _fields_=[(k,P) for k in 'x cp rho labels order inv codes scale term winner error'.split()]+[(k,I) for k in 'n layout policy packed'.split()]
@lru_cache(None)
def library():
    lib=ct.CDLL(str(CACHE/'encoder.so'))
    lib.launch.argtypes=[P,I,I,I,P,P]
    lib.finalize.argtypes=[I]+[P]*10
    return lib
@lru_cache(None)
def grid():
    return torch.tensor(RHO,device='cuda',dtype=torch.float32)
def ptr(t):return None if t is None else t.data_ptr()
def stream():return torch.cuda.current_stream().cuda_stream
def run(x,b,code,scale,flag,*,cp=None,labels=None,order=None,inv=None,layout=0,policy=0,term=None,win=None,w=1):
    n,d=x.shape
    assert x.is_contiguous() and x.dtype==torch.float32 and code.is_contiguous() and len(code)==n
    assert not cp_is_bad(cp,d)
    args=Args(*(ptr(t) for t in (x,cp,grid(),labels,order,inv,code,scale,term,win,flag)),n,layout,policy,int(code.dtype!=torch.int16))
    err=library().launch(ct.byref(args),d,b,w,stream(),None)
    if err:raise RuntimeError((err,d,b,w))
def cp_is_bad(t,d):
    return t is not None and (not t.is_contiguous() or t.dtype!=torch.float32 or t.shape[1]!=d)
def resource(d,b,w):
    v=(I*4)()
    assert library().launch(ct.byref(Args()),d,b,w,stream(),ct.byref(v))==0
    return dict(reg=v[0],local=v[1],shared=v[2],occupancy=v[3]/2048)
def finish(order,cr,terms,bias,flag):
    e=library().finalize(len(cr),*(ptr(v) for v in [order,cr,*terms,*bias,flag]),stream())
    if e:raise RuntimeError(e)
