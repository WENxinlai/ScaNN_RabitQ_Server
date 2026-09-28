"""GPU-resident NSW queries; search/sync/download are separate timing boundaries."""
import ctypes as C
from pathlib import Path
import numpy as np

CACHE=Path(__file__).resolve().parents[2]/'.cache/ganns'

class GannsNSW:
    def __init__(self, base, query, graph_path=None):
        x=np.ascontiguousarray(base,dtype=np.float32)
        q=np.ascontiguousarray(query,dtype=np.float32)
        if x.ndim!=2 or q.ndim!=2 or x.shape[1]!=q.shape[1]:
            raise ValueError('Expected base/query matrices with matching dimensions')
        if x.shape[1] not in (128,200,512) or not np.isfinite(x).all() or not np.isfinite(q).all():
            raise ValueError('Unsupported dimension or nonfinite input')
        n,bits,g=len(x),5,None
        if graph_path is not None:
            raw=np.fromfile(graph_path,dtype=np.int32)
            if len(raw)<2: raise ValueError('Truncated graph')
            n,bits=map(int,raw[:2])
            if n!=len(x) or not 1<=bits<=8 or len(raw)!=2+(n<<bits):
                raise ValueError('Graph header/length mismatch')
            g=np.ascontiguousarray(raw[2:])
            if (g<0).any() or (g>n).any(): raise ValueError('Invalid graph IDs (n is sentinel)')
        self.lib=C.CDLL(str(CACHE/f'build_{x.shape[1]}'/'resident.so'))
        self.lib.ganns_error.restype=C.c_char_p
        self.lib.ganns_create.argtypes=[C.c_void_p]*3+[C.c_int]*3
        self.lib.ganns_create.restype=C.c_void_p
        self.lib.ganns_search.argtypes=[C.c_void_p]+[C.c_int]*3
        self.lib.ganns_download.argtypes=[C.c_void_p,C.c_void_p,C.c_int]
        self.lib.ganns_destroy.argtypes=[C.c_void_p]
        self.lib.ganns_destroy.restype=None
        self.lib.ganns_build.argtypes=[C.c_void_p]
        self.lib.ganns_build_params.argtypes=[C.c_void_p,C.c_int,C.c_int]
        self.lib.ganns_release_graph.argtypes=[C.c_void_p]
        self.lib.ganns_graph_download.argtypes=[C.c_void_p,C.c_void_p]
        self.lib.ganns_original.argtypes=[C.c_void_p]*4+[C.c_int]*5
        self.handle=self.lib.ganns_create(x.ctypes.data,q.ctypes.data,g.ctypes.data if g is not None else None,n,len(q),bits)
        if not self.handle: raise RuntimeError(self.lib.ganns_error().decode())
        self.x,self.q,self.g,self.bits=x,q,g,bits
        self.sync()

    def check(self,code):
        if code: raise RuntimeError(self.lib.ganns_error().decode())

    def search(self,batch,M,e):
        if not self.handle: raise RuntimeError('Index closed')
        self.check(self.lib.ganns_search(self.handle,batch,M,e))

    def sync(self): self.check(self.lib.ganns_sync())

    def build(self, d_min=16, m_build=64):
        if (d_min, m_build) == (16, 64):
            self.check(self.lib.ganns_build(self.handle))
        else:
            self.check(self.lib.ganns_build_params(self.handle, d_min, m_build))
            self.bits = int(np.log2(d_min)) + 1

    def release_graph(self):
        self.check(self.lib.ganns_release_graph(self.handle))
        self.bits = 5

    def graph(self):
        out=np.empty((len(self.x),1<<self.bits),dtype=np.int32)
        self.check(self.lib.ganns_graph_download(self.handle,out.ctypes.data))
        return out

    def download(self,batch):
        out=np.empty((batch,10),dtype=np.int32)
        self.check(self.lib.ganns_download(self.handle,out.ctypes.data,batch))
        return out

    def original(self,batch,M,e):
        if not 0<batch<=len(self.q): raise ValueError('Invalid batch')
        out=np.empty((batch,10),dtype=np.int32)
        self.check(self.lib.ganns_original(self.x.ctypes.data,self.q.ctypes.data,
                   self.g.ctypes.data,out.ctypes.data,len(self.x),batch,self.bits,M,e))
        return out

    def close(self):
        if self.handle:
            self.lib.ganns_destroy(self.handle); self.handle=None

def write_fvecs(path,array):
    x=np.ascontiguousarray(array,dtype=np.float32)
    rows=np.empty((len(x),x.shape[1]+1),dtype=np.int32)
    rows[:,0]=x.shape[1]; rows[:,1:]=x.view(np.int32)
    rows.tofile(path)
