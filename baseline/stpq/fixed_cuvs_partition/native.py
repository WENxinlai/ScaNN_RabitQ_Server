import ctypes as ct
import numpy as np
import torch
from .common import CACHE

class Native:
    def __init__(self,x,k,fast,centers=None,labels=None,export=False):
        self.lib=ct.CDLL(str(CACHE/'libfixed.so'));p=ct.c_void_p;i=ct.c_int;i64=ct.c_int64
        self.lib.fx_error.restype=ct.c_char_p
        self.lib.fx_build.restype=p;self.lib.fx_build.argtypes=[p,i64,i,i,i,p,p,p,p,p]
        self.lib.fx_search.argtypes=[p,p,i64,i,i,p,p,p]
        self.lib.fx_free.argtypes=[p];self.lib.fx_labels.argtypes=[p,p]
        self.lib.fx_inventory.argtypes=[p,p];self.lib.fx_encode_seconds.restype=ct.c_double
        self.export_centers=torch.empty((k,x.shape[1]),device=x.device) if export else None
        self.export_labels=torch.empty(len(x),device=x.device,dtype=torch.uint32) if export else None
        ptr=lambda x:None if x is None else x.data_ptr()
        self.handle=self.lib.fx_build(x.data_ptr(),len(x),x.shape[1],k,int(fast),ptr(centers),ptr(labels),ptr(self.export_centers),ptr(self.export_labels),torch.cuda.current_stream().cuda_stream)
        if not self.handle:raise RuntimeError(self.lib.fx_error().decode())
        self.encode_seconds=self.lib.fx_encode_seconds();self.n=len(x);self.k=k

    def close(self):
        if self.handle:self.lib.fx_free(self.handle);self.handle=None

    def search(self,q,tc,with_route=False):
        ids=torch.empty((len(q),10),dtype=torch.int64,device=q.device)
        dist=torch.empty((len(q),10),device=q.device)
        route=torch.empty((len(q),tc),dtype=torch.int32,device=q.device) if with_route else None
        status=self.lib.fx_search(self.handle,q.data_ptr(),len(q),q.shape[1],tc,ids.data_ptr(),dist.data_ptr(),None if route is None else route.data_ptr())
        if status:raise RuntimeError(self.lib.fx_error().decode())
        return ids,dist,route

    def labels(self):
        labels=torch.full((self.n,),4294967295,dtype=torch.uint32,device='cuda')
        if self.lib.fx_labels(self.handle,labels.data_ptr()):raise RuntimeError(self.lib.fx_error().decode())
        return labels

    def inventory(self):
        out=np.zeros((13,2),dtype=np.uint64)
        if self.lib.fx_inventory(self.handle,out.ctypes.data):raise RuntimeError(self.lib.fx_error().decode())
        names=['short_codes','long_codes','extra_factors','ids','cluster_metadata','short_factors','rotated_centers','rotation','extra_rotated_centers','workspace_normalized','workspace_binary','workspace_rotated','workspace_padded']
        seen=set();rows=[]
        for name,(ptr,size) in zip(names,out):
            ptr,size=int(ptr),int(size)
            if size and ptr not in seen:rows.append(dict(name=name,pointer=ptr,bytes=size,kind='retained_build_workspace' if name.startswith('workspace') else 'index'));seen.add(ptr)
        return rows
