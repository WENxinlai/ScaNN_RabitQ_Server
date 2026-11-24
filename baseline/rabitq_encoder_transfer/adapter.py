"""Native encoder -> unpacked 8-bit codes -> existing IP query kernel.

Preserve the IP estimator c.q + (L/g)*(y.qP). Native L2 additive factors
are audited but deliberately not inserted into the IP score.
"""
import ctypes as C
import time
from copy import copy
import torch
import torch.nn.functional as F
from .compile import CACHE

def library():
    lib=C.CDLL(str(CACHE/'bridge.so'))
    lib.encode.argtypes=[C.c_void_p]*3+[C.c_int]*4+[C.c_void_p]*5
    lib.encode.restype=C.c_int;lib.bridge_error.restype=C.c_char_p
    return lib

def native(x,centers,labels,fast,check_rotation=False):
    n,d=x.shape;D=(d+63)//64*64
    assert x.dtype==centers.dtype==torch.float32 and x.is_contiguous() and centers.is_contiguous()
    if check_rotation:assert d==D
    lib=library()
    codes=torch.empty(n,D,device=x.device,dtype=torch.uint8)
    factors=torch.empty(n,2,device=x.device,dtype=torch.float32)
    p=torch.empty(D,D,device=x.device,dtype=torch.float32)
    # Native cluster quantization launches a zero-sized grid on empty clusters.
    # Compact only the encoder's center table; preserve original labels/layout
    # in the query index. The selected center for every vector is unchanged.
    active,inverse=torch.unique(labels,sorted=True,return_inverse=True)
    centers=centers[active].contiguous()
    eye=torch.eye(D,device=x.device);l=inverse.to(torch.uint32).contiguous()
    rotated=torch.empty_like(x) if check_rotation else None
    rc=lib.encode(x.data_ptr(),centers.data_ptr(),l.data_ptr(),n,d,len(centers),int(fast),
        codes.data_ptr(),factors.data_ptr(),eye.data_ptr(),p.data_ptr(),rotated.data_ptr() if rotated is not None else None)
    if rc:raise RuntimeError(lib.bridge_error().decode())
    return codes,factors,p,rotated

def build(b,x,centers,fast):
    torch.cuda.synchronize();start=time.perf_counter()
    codes,factors,p,_=native(x,centers,b.assignments,fast)
    torch.cuda.synchronize();encode_s=time.perf_counter()-start;start2=time.perf_counter()
    # Convert native -2L/g into the kernel's separate L and 1/g arrays.
    # Zero residuals contribute zero; never divide by zero or emit inf halfs.
    norms=torch.linalg.vector_norm(x-centers[b.assignments],dim=1)
    scales=torch.where(norms>0,-factors[:,1]/(2*norms),torch.zeros_like(norms))
    out=copy(b);out.codes=codes[b.ids].contiguous();out.scales=scales[b.ids].half();out.norms=norms[b.ids].half()
    out.p=p.half();out.centers=out.raw_centers@out.p
    torch.cuda.synchronize();adapt_s=time.perf_counter()-start2
    out.prep=dict(native_encode_unpack_rotation_s=encode_s,factor_reorder_s=adapt_s,total_s=time.perf_counter()-start)
    return out,dict(codes=codes,factors=factors,p=p,scales=scales,norms=norms)
