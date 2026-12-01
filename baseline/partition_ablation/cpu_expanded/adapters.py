import ctypes
import importlib.util
import time
import numpy as np
from .common import LIB, FAISS_SOURCE

def revisited(x, k, iterations=100):
    lib=ctypes.CDLL(str(LIB))
    fp=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.revisited.argtypes=[fp,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,fp,ip]
    lib.revisited.restype=ctypes.c_int
    start=time.perf_counter()
    c=np.empty((k,x.shape[1]),np.float32); labels=np.empty(len(x),np.int32)
    rc=lib.revisited(x,len(x),x.shape[1],k,100,iterations,c,labels)
    if rc:raise RuntimeError(f'revisited return code {rc}')
    return c,labels,dict(preparation_s=time.perf_counter()-start,
                         seed=100,iter_parameter=iterations,maxdiff=1,switch_postprocess=0,
                         native_arithmetic='FP64',output_arithmetic='FP32 centers',
                         parallelism='native single thread, affinity capped at 8 cores')

def faiss_penalty(x,c):
    import faiss
    faiss.omp_set_num_threads(8)
    spec=importlib.util.spec_from_file_location('pinned_faiss_clustering',FAISS_SOURCE)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    start=time.perf_counter()
    labels,stats=mod.balanced_assignment_with_penalties(x,c,alpha=.03,num_iter=20,maxk=min(100,len(c)))
    elapsed=time.perf_counter()-start
    stats={k:float(v) for k,v in stats.items()}
    return c,labels,dict(preparation_s=elapsed,alpha=.03,num_iter=20,maxk=min(100,len(c)),
                         faiss_version=faiss.__version__,centers_fixed=True,stats=stats)
