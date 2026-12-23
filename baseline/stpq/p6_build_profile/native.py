from .common import *
import ctypes as ct,torch
from baseline.stpq.fixed_cuvs_partition.native import Native as OriginalNative
class Native(OriginalNative):
 def __init__(self,x,c=None,l=None,prepare=False):
  self.lib=ct.CDLL(str(CACHE/'native.so'));p=ct.c_void_p;i=ct.c_int;i64=ct.c_int64
  self.lib.fx_error.restype=ct.c_char_p;self.lib.fx_build.restype=p;self.lib.fx_build.argtypes=[p,i64,i,i,i,p,p,p,p,p]
  self.lib.fx_search.argtypes=[p,p,i64,i,i,p,p,p];self.lib.fx_free.argtypes=[p];self.lib.fx_labels.argtypes=[p,p];self.lib.fx_inventory.argtypes=[p,p]
  self.lib.p6_prepare.restype=p;self.lib.p6_prepare.argtypes=[p,i64,i,i,p,p];self.lib.p6_encode.argtypes=[p,p,p];self.lib.p6_finish.argtypes=[p,i64,i,p]
  self.n=len(x);self.k=2000;st=torch.cuda.current_stream().cuda_stream
  if prepare:self.handle=self.lib.p6_prepare(x.data_ptr(),len(x),x.shape[1],2000,l.data_ptr(),st)
  else:self.handle=self.lib.fx_build(x.data_ptr(),len(x),x.shape[1],2000,0,None if c is None else c.data_ptr(),None if l is None else l.data_ptr(),None,None,st)
  if not self.handle:raise RuntimeError(self.lib.fx_error().decode())
 def encode(self,x,c):
  if self.lib.p6_encode(self.handle,x.data_ptr(),c.data_ptr()):raise RuntimeError(self.lib.fx_error().decode())
 def finish(self):
  if self.lib.p6_finish(self.handle,self.n,self.k,torch.cuda.current_stream().cuda_stream):raise RuntimeError(self.lib.fx_error().decode())
def partition(x,profile=False):
 lib=ct.CDLL(str(CACHE/'native.so'));p=ct.c_void_p
 lib.p6_partition.argtypes=[p,ct.c_int64,ct.c_int,ct.c_int,p,p,p,p];lib.p6_partition.restype=ct.c_int;lib.p6_partition_error.restype=ct.c_char_p
 c=torch.empty((2000,x.shape[1]),device='cuda');l=torch.empty(len(x),device='cuda',dtype=torch.uint32);times=np.zeros(2,np.float64)
 status=lib.p6_partition(x.data_ptr(),len(x),x.shape[1],2000,c.data_ptr(),l.data_ptr(),torch.cuda.current_stream().cuda_stream,times.ctypes.data if profile else None)
 if status:raise RuntimeError(lib.p6_partition_error().decode())
 return c,l.long(),dict(train_gpu_s=float(times[0]),assign_gpu_s=float(times[1])) if profile else None
def query(idx,q,mapping,zeros,tc):
 ids,dist,_=idx.search(q,tc);valid=(ids>=0)&(ids<len(mapping));ids=mapping[ids.clamp(0,len(mapping)-1)].masked_fill(~valid,-1);score=(1-dist*.5).masked_fill(~valid,-torch.inf)
 if len(zeros):
  ids=torch.cat((ids,zeros[None].expand(len(q),-1)),1);score=torch.cat((score,torch.zeros((len(q),len(zeros)),device='cuda')),1);ids=ids.gather(1,score.topk(10,1).indices)
 return torch.where((q.square().sum(1)==0)[:,None],torch.arange(10,device='cuda')[None],ids)
