"""Resident BANG adapter; allocation/upload/download outside search timing."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from setup import ROOT,CACHE,NVCC,BANG_REV,source
from check import read_bin

def compile_resident(dim,chunks,length,capacity_floor=0):
    if capacity_floor not in (0,512):raise ValueError("Unsupported capacity floor")
    if dim not in (128,200,512) or not 1<=chunks<=dim or not 16<=length<=512:raise ValueError('Invalid build configuration')
    src=source('source','https://github.com/karthik86248/BANG-Billion-Scale-ANN.git',BANG_REV)/'BANG_Inmemory'
    target=CACHE/(f'resident/d{dim}_c{chunks}_l{length}' + (f'_floor{capacity_floor}' if capacity_floor else ''));target.mkdir(parents=True,exist_ok=True)
    h=(src/'parANN.h').read_text();start=h.index('#define NYTIMES');end=h.index('__global__ void populate_pqDist_par')
    h=h[:start]+f'''typedef float datatype_t;
#define D {dim}
#define L {length}
#define CHUNKS {chunks}
#define INDEX_ENTRY_LEN {4*dim+260}
__device__ __constant__ unsigned bang_medoid;
#define MEDOID bang_medoid
'''+h[end:]
    cu=(src/'parANN.cu').read_text(); kernels=cu[cu.index('__global__ void'):]
    header='#define R 64\n#define BF_ENTRIES 399887U\n#define BF_MEMORY 399888U\n#define MAX_PARENTS_PERQUERY ((L+120) > (2*L) ? (L+120) : (2*L))\n#define SIZEPARENTLIST 2\n'+h+'\n'+kernels
    if capacity_floor:
        header=header.replace('#define MAX_PARENTS_PERQUERY ((L+120) > (2*L) ? (L+120) : (2*L))', f'#define MAX_PARENTS_PERQUERY {max(capacity_floor,length+120,2*length)}')
    (target/'device.cuh').write_text(header)
    cpp=Path(__file__).with_suffix('.cu');lib=target/'resident.so'
    digest=hashlib.sha256(header.encode()+cpp.read_bytes()).hexdigest()
    meta=target/'BUILD.json'
    if not lib.exists() or not meta.exists() or json.loads(meta.read_text())['source_sha256']!=digest:
        command=[str(NVCC),str(cpp),'-I',str(target),'-std=c++14','-arch=sm_70','-O3','--shared','-Xcompiler=-fPIC','-o',str(lib)]
        subprocess.run(command,check=True)
        meta.write_text(json.dumps(dict(upstream=BANG_REV,source_sha256=digest,kernel_sha256=hashlib.sha256(kernels.encode()).hexdigest(),
                    dim=dim,chunks=chunks,L=length,capacity_floor=capacity_floor,parent_capacity=max(capacity_floor,length+120,2*length),command=command,binary_sha256=hashlib.sha256(lib.read_bytes()).hexdigest()),indent=2)+'\n')
    return lib

class Bang:
    def __init__(self,graph_path,prefix,query,medoid,length,library=None,defer_query=False):
        q=np.ascontiguousarray(query,dtype='<f4');d=q.shape[1]
        graph=np.memmap(graph_path,dtype='u1',mode='r');entry=d*4+260
        if graph.size%entry:raise ValueError('Graph length mismatch')
        n=graph.size//entry
        codes=read_bin(str(prefix)+'_pq_compressed.bin','u1');chunks=codes.shape[1]
        if len(codes)!=n:raise ValueError('Codes/graph count mismatch')
        pivots=read_bin(str(prefix)+'_pq_pivots.bin','<f4').T.copy()
        offsets=read_bin(str(prefix)+'_pq_pivots.bin_chunk_offsets.bin','<u4').ravel()
        centroid=read_bin(str(prefix)+'_pq_pivots.bin_centroid.bin','<f4').ravel()
        if pivots.shape!=(d,256) or len(offsets)!=chunks+1 or len(centroid)!=d:raise ValueError('PQ shape mismatch')
        perm=read_bin(str(prefix)+'_pq_pivots.bin_rearrangement_perm.bin','<u4').ravel()
        if not np.array_equal(perm,np.arange(d)):raise ValueError('Nonidentity PQ permutation unsupported')
        self.lib=C.CDLL(str(library or compile_resident(d,chunks,length)),mode=C.RTLD_LOCAL)
        self.lib.bang_error.restype=C.c_char_p
        self.lib.bang_create.argtypes=[C.c_void_p]*6+[C.c_int,C.c_int,C.c_uint];self.lib.bang_create.restype=C.c_void_p
        for name in ('bang_search','bang_sync'):getattr(self.lib,name).argtypes=[C.c_void_p]
        self.lib.bang_set_query.argtypes=[C.c_void_p,C.c_void_p]
        self.lib.bang_download.argtypes=[C.c_void_p,C.c_void_p];self.lib.bang_destroy.argtypes=[C.c_void_p];self.lib.bang_destroy.restype=None
        self.batch=len(q);self.handle=self.lib.bang_create(graph.ctypes.data,codes.ctypes.data,pivots.ctypes.data,offsets.ctypes.data,centroid.ctypes.data,None if defer_query else q.ctypes.data,n,len(q),medoid)
        if not self.handle:raise RuntimeError(self.lib.bang_error().decode())
    def check(self,code):
        if code:raise RuntimeError(self.lib.bang_error().decode())
    def set_query(self,q):
        q=np.ascontiguousarray(q,dtype='<f4');self.check(self.lib.bang_set_query(self.handle,q.ctypes.data))
    def search(self):self.check(self.lib.bang_search(self.handle))
    def sync(self):self.check(self.lib.bang_sync(self.handle))
    def download(self):
        ids=np.empty((10,self.batch),dtype='<u4');self.check(self.lib.bang_download(self.handle,ids.ctypes.data));return ids.T.copy()
    def close(self):
        if self.handle:self.lib.bang_destroy(self.handle);self.handle=None
