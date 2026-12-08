"""L2 routing adapter, sharing the frozen CUDA v2 scanning/reranking kernels."""
import time
import sys
from pathlib import Path
import numpy as np
import torch
from baseline.stpq import cuda_v2,decoupled
# Existing offline codec uses sibling imports; match its established loader path.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.stpq.decoupled_v2 import quantize
from baseline.query_kernels.routing import prepare

@torch.no_grad()
def build(x,c,labels,dh,fp16=False):
    torch.cuda.synchronize();start=time.perf_counter();times={}
    if not fp16:
        sample=np.random.default_rng(100).choice(len(x),min(100000,len(x)),replace=False)
        z=(x[sample]-c[labels[sample]]).double();cov=z.T@z/len(z)
        _,p=torch.linalg.eigh(cov);p=p.flip(1).float();del z,cov
        torch.cuda.synchronize();times['pca_s']=time.perf_counter()-start
    t=time.perf_counter();order=torch.argsort(labels,stable=True)
    counts=torch.bincount(labels,minlength=len(c))
    offsets=torch.cat([torch.zeros(1,device=x.device,dtype=torch.long),counts.cumsum(0)]).int()
    index=dict(centers=c,center_norms=c.square().sum(1),offsets=offsets,originals=order.int())
    torch.cuda.synchronize();times['metadata_s']=time.perf_counter()-t
    t=time.perf_counter()
    if fp16:
        index['vectors']=x[order].half();torch.cuda.synchronize()
        times['convert_layout_s']=time.perf_counter()-t
        times['encode_s']=None
    else:
        n,d=x.shape
        uh=torch.empty((n,dh),device=x.device,dtype=torch.half)
        ut=torch.empty((n,d-dh),device=x.device,dtype=torch.int8)
        us=torch.empty((n,(d-dh)//32),device=x.device,dtype=torch.half)
        for st in range(0,n,16384):
            rot=(x[st:st+16384]-c[labels[st:st+16384]])@p
            _,code,scale=quantize(rot[:,dh:],8)
            uh[st:st+16384]=rot[:,:dh].half();ut[st:st+16384]=code.reshape(len(rot),-1);us[st:st+16384]=scale
        torch.cuda.synchronize();times['encode_s']=time.perf_counter()-t;t=time.perf_counter()
        index.update(head=uh[order].contiguous(),tail=ut[order].contiguous(),scales=us[order].contiguous(),p=p,dh=dh)
        del uh,ut,us,rot,code,scale
        torch.cuda.synchronize();times['layout_s']=time.perf_counter()-t
    times['total_s']=time.perf_counter()-start
    return index,times

def route(c,norms,q,tc):
    ip=q@c.T
    cl=(2*ip-norms).topk(tc,dim=1,sorted=True).indices
    return cl,ip.gather(1,cl)

@torch.no_grad()
def search(index,q,tc,r,lk,fp16=False,details=False):
    if fp16:qh=q.half()
    else:qr=(q@index['p']).half();qh=qr[:,:index['dh']].contiguous()
    cl,vals=route(index['centers'],index['center_norms'],q,tc)
    qi,ra,ptr,_,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(index['centers']))
    if fp16:
        scores,rows=cuda_v2.extension().full_tiled(index['vectors'],qh,index['offsets'],qi,ra,ptr,tc)
        keys=cuda_v2.extension().merge_keys(scores,rows,index['originals']);at=keys.topk(10,dim=1).indices
        selected=rows.gather(1,at);ids=index['originals'][selected.clamp_min(0).long()]
        ids=ids.masked_fill(selected<0,-1);out=scores.gather(1,at)
        return ids,out,{'clusters':cl} if details else {}
    scores,rows=cuda_v2.extension().stage1(index['head'],qh,index['offsets'],qi,ra,ptr,cs,tc,lk)
    if tc<=1024:
        ids,out,ci,hs=cuda_v2.extension().fused(scores,rows,index['tail'],index['scales'],qr,index['originals'],index['dh'],lk,r,details)
    else:
        hs,ci=decoupled.merge(scores,rows,index['originals'],r)
        ids,out=decoupled.extension().stage2(index['tail'],index['scales'],qr,ci,hs,index['originals'],index['dh'])
    return ids,out,dict(clusters=cl,candidates=ci,head_scores=hs,rotated_query=qr) if details else {}

def merge_zero(ids,scores,mapping,zeros,q):
    valid=(ids>=0)&(ids<len(mapping))
    ids=mapping[ids.clamp(0,len(mapping)-1).long()].masked_fill(~valid,-1)
    scores=scores.masked_fill(~valid,-torch.inf)
    if len(zeros):
        ids=torch.cat((ids,zeros[None].expand(len(q),-1)),1)
        scores=torch.cat((scores,torch.zeros((len(q),len(zeros)),device=q.device)),1)
        at=scores.topk(10,dim=1).indices;ids=ids.gather(1,at)
    zq=q.square().sum(1)==0
    return torch.where(zq[:,None],torch.arange(10,device=q.device)[None],ids)
