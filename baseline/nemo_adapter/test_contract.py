"""Tests for metric, input interpretation, cross-only semantics and native filtering."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmark import metrics
from cross_stages import cross_pairwise,filter_native,native_cluster
from benchmark_cross_dataset_dedup import read_fvec,normalize,load_data,sha

def main():
    torch.backends.cuda.matmul.allow_tf32=False
    with tempfile.TemporaryDirectory(dir='/home/lwx/.cache') as tmp:
        root=Path(tmp)
        x=np.array([[1.25,-2.5,3.],[.1,5.,-6.]],dtype='<f4')
        packed=np.empty((2,4),dtype='<i4');packed[:,0]=3;packed[:,1:]=x.view('<i4');packed.tofile(root/'x.fvecs')
        assert np.array_equal(read_fvec(root/'x.fvecs',2),x)
        # q0 and q1 duplicate each other but have no matching base in their assigned cluster.
        base=np.array([[1.,0.],[0.,1.],[-1.,0.]],dtype='f4')
        query=np.array([[0.,1.],[0.,1.],[1.,0.]],dtype='f4')
        labels=torch.tensor([0,1,0],device='cuda');ql=torch.zeros(3,device='cuda',dtype=torch.long)
        scores,witness=cross_pairwise(torch.from_numpy(base).cuda(),torch.from_numpy(query).cuda(),labels,ql,2)
        assert np.array_equal(scores.cpu().numpy(),[0.,0.,1.])
        assert bool((labels[witness]==ql).all())
        sf=root/'scores.parquet';pd.DataFrame({'id':[0,1,2],'cosine_sim_score':scores.cpu().numpy()}).to_parquet(sf,index=False)
        for tau in [.5,1.]:
            deleted,kept=filter_native(sf,query,tau,root/f't{tau}')
            assert np.array_equal(deleted,[2]) and np.array_equal(kept,[0,1])
        allmiss=metrics(np.zeros(2,dtype=bool),np.ones(2,dtype=bool));assert allmiss['f1']==0 and allmiss['recall']==0
        empty=metrics(np.zeros(2,dtype=bool),np.zeros(2,dtype=bool));assert empty['recall'] is None and empty['f1'] is None
    # Independent queries: verify the native routing and blocked cross stage
    # against a dense masked oracle, including CUDA stream handoff.
    rng=np.random.default_rng(17)
    base=normalize(rng.normal(size=(2048,128)).astype('f4'))
    query=normalize(rng.normal(size=(64,128)).astype('f4'))
    xb=torch.from_numpy(base).cuda();xq=torch.from_numpy(query).cuda()
    model,labels,qlabels=native_cluster(xb,xq,16,5,100)
    import cupy as cp
    centers=torch.from_dlpack(cp.asarray(model.kmeans.cluster_centers_))
    torch.cuda.synchronize()
    def closest(x):
        return (x.square().sum(1,keepdim=True)+centers.square().sum(1)[None,:]-2*x@centers.T).argmin(1)
    assert torch.equal(labels,closest(xb)) and torch.equal(qlabels,closest(xq))
    score,witness=cross_pairwise(xb,xq,labels,qlabels,16)
    dense=xq@xb.T;dense[qlabels[:,None]!=labels[None,:]]=-torch.inf
    expected,expected_ids=dense.max(1)
    assert torch.allclose(score,expected,atol=2e-6,rtol=0)
    assert torch.equal(witness,expected_ids)
    print('PASS: fvecs bit interpretation; cross-only pairs; threshold equality; native removal; undefined metrics; native cluster routing; blocked vs dense masked oracle')
if __name__=='__main__':main()
