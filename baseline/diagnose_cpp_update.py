"""Isolated C++ dispatch prototype; does not change running benchmark sources."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import time
import numpy as np
import torch
from torch.utils.cpp_extension import load
import scann_indexing as ref
from baseline.index_build_kernels.optimized import Builder,load_extension

torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
load_extension()
cpp=load(name='anisotropic_centers_cpp_v1',sources=['baseline/index_build_kernels/centers.cpp'],
         extra_cflags=['-O3'],with_cuda=True)
x=torch.from_numpy(np.load('.cache/anns_confirmed/LAION/run_20260914_final/base.npy')).cuda()
torch.manual_seed(100); c=x[torch.randperm(len(x))[:2000]]
b=Builder(x,ref.compute_eta(x,.1))
labels,losses=b.assign(c)
_,ids=torch.sort(labels)
counts=torch.bincount(labels,minlength=2000)
bounds=torch.cat((counts.new_zeros(1),counts.cumsum(0))).cpu()
torch.cuda.synchronize(); start=time.perf_counter()
expected=b.update(labels,c.clone());torch.cuda.synchronize()
old=time.perf_counter()-start
torch.cuda.synchronize();start=time.perf_counter()
actual,fallbacks=cpp.update_centers(x,ids,bounds,b.a,b.b,b.eta,b.eye,c.clone())
torch.cuda.synchronize();elapsed=time.perf_counter()-start
result=dict(compatible_update_s=old,cpp_update_s=elapsed,equal=bool(torch.equal(expected,actual)),
            max_error=float((expected-actual).abs().max()),fallbacks=fallbacks)
print(result,flush=True)
with Path(sys.argv[1]).open('x') as f:json.dump(result,f,indent=2)
