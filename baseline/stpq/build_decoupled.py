"""Reuse v2 partitions/PCA convention; never rerun clustering or change production."""
import sys,time,json
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT,HERE):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from offline_feasibility import load,sha,dump
from decoupled_v2 import quantize,normalized,CACHE
CONFIG={'SIFT':(64,128),'GIST':(160,64),'LAION':(256,128)}

def data(ds):
    if ds=='GIST':
        z=np.load(CACHE/'GIST_partition.npz')
        x=np.load(CACHE/'GIST_base.npy',mmap_mode='r');q=np.load(CACHE/'GIST_query.npy')
        c,l=z['centers'],z['labels'];gt=np.load(CACHE/'GIST_ID_gt.npy');m=json.loads((CACHE/'GIST_manifest.json').read_text())
    else:
        x,q,gt,c,l,m=load(ds,None)
        if ds=='LAION':
            q=normalized(np.load(ROOT/'LAION/img_emb_0.npy',mmap_mode='r')[1000000:1000448]);gt=np.load(CACHE/'LAION_ID_gt.npy')
    return x,q,gt[:len(q),:10],c,l,m

def resident(index):
    return {k:v.numel()*v.element_size() for k,v in index.items() if isinstance(v,torch.Tensor)}

@torch.no_grad()
def build(x,c,labels,dh):
    torch.cuda.synchronize();t=time.perf_counter();times={}
    sample=np.random.default_rng(100).choice(len(x),100000,replace=False)
    z=(x[sample]-c[labels[sample]]).double();cov=z.T@z/len(z)
    _,p=torch.linalg.eigh(cov);p=p.flip(1).float();del z,cov
    torch.cuda.synchronize();times['pca_s']=time.perf_counter()-t;t=time.perf_counter()
    order=torch.argsort(labels,stable=True);counts=torch.bincount(labels,minlength=len(c))
    offsets=torch.cat([torch.zeros(1,device=x.device,dtype=torch.long),counts.cumsum(0)]).int()
    n,d=x.shape;head=torch.empty((n,dh),device=x.device,dtype=torch.half);tail=torch.empty((n,d-dh),device=x.device,dtype=torch.int8);scales=torch.empty((n,(d-dh)//32),device=x.device,dtype=torch.half)
    # Same GEMM shapes as offline v2; order only after rotation/quantization.
    unsorted_head=torch.empty_like(head);unsorted_tail=torch.empty_like(tail);unsorted_scale=torch.empty_like(scales)
    for st in range(0,n,16384):
        rot=(x[st:st+16384]-c[labels[st:st+16384]])@p
        _,code,scale=quantize(rot[:,dh:],8)
        unsorted_head[st:st+16384]=rot[:,:dh].half();unsorted_tail[st:st+16384]=code.reshape(len(rot),-1);unsorted_scale[st:st+16384]=scale
    for st in range(0,n,16384):
        o=order[st:st+16384];head[st:st+16384]=unsorted_head[o];tail[st:st+16384]=unsorted_tail[o];scales[st:st+16384]=unsorted_scale[o]
    idx=dict(head=head,tail=tail,scales=scales,p=p,centers=c,offsets=offsets,originals=order.int(),dh=dh)
    torch.cuda.synchronize();times['rotate_encode_layout_s']=time.perf_counter()-t
    times['total_s']=sum(times.values())
    return idx,times
