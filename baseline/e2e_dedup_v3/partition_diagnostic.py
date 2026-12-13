"""Read-only comparison of public fit/predict, native export, archived output."""
import ctypes as ct
import numpy as np
import torch
from .common import *
from .native_partition import compile_bridge
from baseline.stpq.fixed_cuvs_partition.native import Native
from baseline.stpq.pure_quant_comparison.common import inputs,partition

@torch.no_grad()
def main():
    from .preflight import exclusive
    configure();exclusive();ds='LAION';x0,_,_=inputs(ds);x=torch.as_tensor(np.array(x0),device='cuda');cn,ln,_=partition(ds)
    lib=ct.CDLL(str(compile_bridge()));lib.partition_fit.argtypes=[ct.c_void_p,ct.c_int64,ct.c_int64,ct.c_int64,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    data=[('archive',cn,ln)]
    for name in ['public1','public2','native1','native2']:
        if name.startswith('public'):
            c=torch.empty_like(torch.from_numpy(cn),device='cuda');l=torch.empty(len(x),dtype=torch.uint32,device='cuda')
            assert lib.partition_fit(x.data_ptr(),len(x),x.shape[1],2000,c.data_ptr(),l.data_ptr(),torch.cuda.current_stream().cuda_stream)==0
            torch.cuda.synchronize();c,l=c.cpu().numpy(),l.cpu().numpy()
        else:
            native=Native(x,2000,False,export=True);torch.cuda.synchronize();c,l=native.export_centers.cpu().numpy(),native.export_labels.cpu().numpy();native.close();del native;torch.cuda.empty_cache()
        data.append((name,c,l));np.savez(CACHE/f'partition_diagnostic_{name}.npz',centers=c,labels=l)
    rows=[]
    for i,(name,c,l) in enumerate(data):
        for name2,c2,l2 in data[:i]:
            rows.append(dict(first=name,second=name2,centers_equal=bool(np.array_equal(c,c2)),labels_equal=bool(np.array_equal(l,l2)),
                centers_max_abs_diff=float(np.max(np.abs(c-c2))),label_mismatches=int(np.count_nonzero(l!=l2))))
    dump(OUT/'setup/PARTITION_DIAGNOSTIC.json',dict(comparisons=rows,hashes={name:dict(centers=array_sha(c),labels=array_sha(l)) for name,c,l in data}))

if __name__=='__main__':main()
