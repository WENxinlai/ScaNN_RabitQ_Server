"""Independent CUDA timeline, excluded from formal benchmark."""
import numpy as np
import torch
from .common import *
from .api import Assigner,extension
from baseline.stpq.fixed_cuvs_partition.common import input_dir

def main():
    configure();extension()
    x=torch.from_numpy(np.array(np.load(input_dir('LAION')/'base.npy',mmap_mode='r'),copy=True)).cuda().half()
    c=x[:2000].clone();a=Assigner(VARIANTS[3],batch_size(),2000,x.device)
    for _ in range(2):l,v=a(x,c)
    torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
    for i in range(3):
        torch.cuda.nvtx.range_push('P3B_DUAL_ASSIGN_'+str(i));l,v=a(x,c);torch.cuda.synchronize();torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
    assert torch.isfinite(v).all()
if __name__=='__main__':main()
