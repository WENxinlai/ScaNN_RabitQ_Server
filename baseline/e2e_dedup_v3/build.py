"""Base-only v3 preparation for interchangeable partitions; no query fitting."""
import gc
import time
import numpy as np
import torch
from .common import *
from baseline.stpq.equal_bit_p06.codec import encode, decode, coordinates
from baseline.stpq.equal_bit_offline.quantization import random_orthogonal

@torch.no_grad()
def quantize(x,c,labels,ds):
    n,d=x.shape; mapping=torch.where(x.square().sum(1)>0)[0]; zeros=torch.where(x.square().sum(1)==0)[0]
    assert len(zeros)==(10 if ds=='GIST' else 0)
    ll=labels[mapping].long(); sample=np.random.default_rng(100).choice(len(mapping),100000,replace=False)
    z=(x[mapping[sample]]-c[ll[sample]]).double()
    ev,p=torch.linalg.eigh(z.T@z/len(z)); p=p.flip(1).float(); del z
    dims,bits=SPECS[ds]; reps=[]; cols=[]; hats=[]; head_hats=[]; cr=torch.empty(len(mapping),device='cuda',dtype=torch.float64)
    for st in range(0,len(mapping),8192):
        ids=mapping[st:st+8192]; cc=c[labels[ids].long()]
        cr[st:st+len(ids)]=(cc.double()*(x[ids]-cc).double()).sum(1)
    lo=0; quant_meta=[]
    for width,bit in zip(dims,bits):
        col=p[:,lo:lo+width].clone()
        if bit!=16: col=col@random_orthogonal(width,'cuda')
        raw=torch.empty((len(mapping),width),device='cuda')
        for st in range(0,len(mapping),16384):
            ids=mapping[st:st+16384]; raw[st:st+len(ids)]=(x[ids]-c[labels[ids].long()])@col
        if bit==16: rep=raw.half(); meta={}
        else: rep,meta=encode(raw,bit)
        del raw; reps.append(rep); cols.append(col); quant_meta.append(meta)
        cp=c.double()@col.double(); hh=torch.empty_like(cr); hh16=torch.empty_like(cr)
        for st in range(0,len(mapping),8192):
            sl=slice(st,st+8192); cc=cp[ll[sl]]
            decoded=decode(rep,sl)
            # Preserve P0.6 total-beta arithmetic: multiply the FP32 scale after FP64 dot.
            hh[sl]=(cc*rep[sl].double()).sum(1) if bit==16 else (cc*coordinates(rep,sl).double()).sum(1)*rep['scale'][sl].double()
            hh16[sl]=(cc*decoded.half().double()).sum(1)
        hats.append(hh); head_hats.append(hh16); lo+=width
    pstar=torch.cat(cols,1).contiguous()
    orth=float((pstar.double().T@pstar.double()-torch.eye(d,device='cuda',dtype=torch.float64)).abs().max()); assert orth<1e-5
    bt=(cr-sum(hats)).half(); active=2 if ds=='LAION' else 1; bh=(cr-sum(head_hats[:active])).half()
    mode=2 if ds=='GIST' else 0; aux=bt if mode==2 else (bt.float()-bh.float()).half()
    order=torch.argsort(ll,stable=True); counts=torch.bincount(ll,minlength=len(c))
    idx=dict(mid=reps[1]['code'][order].contiguous(),far=reps[2]['code'][order].contiguous(),
        scale_mid=reps[1]['scale'][order].contiguous(),scale_far=reps[2]['scale'][order].contiguous(),
        beta_head=bh[order].contiguous(),beta_aux=aux[order].contiguous(),centers=c,center_norms=c.square().sum(1),
        p=pstar,dh=256 if ds=='LAION' else dims[0],offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0))).int(),
        originals=order.int(),mapping=mapping,zeros=zeros)
    if ds=='LAION':idx.update(code0=reps[0]['code'][order].contiguous(),scale0=reps[0]['scale'][order].contiguous())
    else:idx['head']=reps[0][order].contiguous()
    inv=tensor_inventory(idx); resident=sum(inv.values()); assert resident/2**20<=CAP[ds],(ds,resident/2**20)
    meta=dict(orthogonality_max_error=orth,mode=mode,dims=dims,bits=bits,base_only_PCA=True,
        pstar_sha256=array_sha(pstar.cpu().numpy()),pca_sample_sha256=array_sha(sample),tensor_bytes=inv,
        index_resident_bytes=resident,index_resident_mib=resident/2**20,quantizer=quant_meta,
        zero_ids=zeros.cpu().tolist(),beta_head_sha256=array_sha(bh.cpu().numpy()),beta_aux_sha256=array_sha(aux.cpu().numpy()))
    return idx,meta

def api(ds):
    if ds=='LAION':from baseline.stpq.decoupled_sc_v3 import api as module
    else:from baseline.stpq.tri_tier_v3 import api as module
    return module

class GPUQuery:
    def __init__(self,base,ds,partition,dest):
        from baseline.stpq.final_e2e.partition import run as sphere
        from baseline.index_build_kernels.optimized import load_extension
        self.ds=ds; self.module=api(ds); self.module.extension(); load_extension()
        # Existing kernels and routing are compiled before preparation timing.
        from baseline.query_kernels.routing import extension as route_extension
        route_extension()
        if partition=='cuvs':
            from .native_partition import compile_bridge
            compile_bridge()
        torch.cuda.synchronize(); start=time.perf_counter()
        self.base=torch.as_tensor(np.array(base),device='cuda'); torch.cuda.synchronize(); transfer=time.perf_counter()-start
        if partition=='spherical':
            z=sphere(self.base,'spherical_f1',ds); c,l=z['centers'],z['labels'].long(); pm=z['metadata']; del z
            partition_s=pm['times']['total_partition_time']
        else:
            from .native_partition import partition as native_partition
            c,l,pm=native_partition(self.base,ds); partition_s=pm['partition_s']
        torch.cuda.synchronize(); qt=time.perf_counter(); self.idx,meta=quantize(self.base,c,l,ds); torch.cuda.synchronize(); quant_s=time.perf_counter()-qt
        self.mode=meta['mode']; total=time.perf_counter()-start
        self.preparation=dict(**meta,build_s=total,host_to_gpu_s=transfer,partition_s=partition_s,quantization_layout_s=quant_s,
            partition_metadata=pm,partition=partition,centers_sha256=array_sha(c.cpu().numpy()),labels_sha256=array_sha(l.cpu().numpy()),
            exact_base_bytes=self.base.numel()*4,resident_gpu_bytes=meta['index_resident_bytes']+self.base.numel()*4)
        cp=CACHE/ds/partition; cp.mkdir(parents=True,exist_ok=True)
        np.savez(cp/'partition.npz',centers=c.cpu().numpy(),labels=l.cpu().numpy())
        # The 3-way packed representation is persisted solely for reproducible recovery, not timed loading.
        torch.save({k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in self.idx.items()},cp/'index.pt')
        dump(dest/'BUILD.json',self.preparation)
        del c,l;gc.collect();torch.cuda.empty_cache()

    @torch.no_grad()
    def query(self,q,tau,tc,r):
        torch.cuda.synchronize(); start=time.perf_counter(); qq=torch.from_numpy(q).to('cuda')
        ids,_,_=self.module.search(self.idx,qq,tc,min(r,tc*LK[self.ds]),LK[self.ds],self.mode)
        valid=(ids>=0)&(ids<len(self.base)); safe=ids.clamp(0,len(self.base)-1).long()
        x=self.base[safe].double(); qd=qq.double(); den=x.norm(dim=-1)*qd.norm(dim=-1)[:,None]
        ss=(x*qd[:,None]).sum(-1)/den.clamp_min(1e-300); ss.masked_fill_(~valid,-torch.inf)
        score,best=ss.max(1); wi=ids.gather(1,best[:,None]).squeeze(1)
        flags=(score>=tau).cpu().numpy(); witness=wi.cpu().numpy(); scores=score.cpu().numpy(); retained=np.flatnonzero(~flags)
        torch.cuda.synchronize()
        return flags,time.perf_counter()-start,dict(witness=witness,scores=scores,retained=retained)
