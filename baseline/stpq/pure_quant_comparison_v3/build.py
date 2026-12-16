"""Fresh base-only PCA/QR/encoding. Never loads a representation/model cache."""
import numpy as np
import torch
from .common import DIMS,BITS,CAP
from baseline.stpq.equal_bit_p06.codec import encode,decode,coordinates
from baseline.stpq.equal_bit_offline.quantization import random_orthogonal
from baseline.stpq.p2a_validation.allocator import solve
from baseline.stpq.pure_quant_comparison.codec import sync_time

@torch.no_grad()
def build(x,c,l,ds,calibration):
    start=sync_time();phase=start
    norm=x.square().sum(1);mapping=torch.where(norm>0)[0];zeros=torch.where(norm==0)[0]
    le=l[mapping];n=len(mapping);d=x.shape[1];del norm
    times={'zero_mapping_s':sync_time()-phase};phase=sync_time()
    sample=np.random.default_rng(100).choice(n,100000,replace=False)
    ids=mapping[sample];z=(x[ids]-c[le[sample]]).double()
    cov=z.T@z/len(z);ev,p=torch.linalg.eigh(cov);p=p.flip(1).float();ev=ev.flip(0)
    del z,cov,ids
    times['pca_fit_s']=sync_time()-phase;phase=sync_time()
    meta=dict(n=len(x),nonzero_n=n,nclusters=len(c),cap_bytes=round(CAP[ds]*2**20),alignment=32,eigenvalues=ev.cpu().tolist())
    selection=solve(meta,calibration,.70)
    times['allocator_s']=sync_time()-phase;phase=sync_time()
    columns=[];lo=0
    for width,bits in zip(DIMS[ds],BITS[ds]):
        cols=p[:,lo:lo+width].clone()
        if bits!=16:cols=cols@random_orthogonal(width,x.device)
        columns.append(cols);lo+=width
    pstar=torch.cat(columns,1).contiguous();del p
    times['rotation_fit_s']=sync_time()-phase;phase=sync_time()
    reps=[];histograms=[]
    for cols,width,bits in zip(columns,DIMS[ds],BITS[ds]):
        raw=torch.empty((n,width),device=x.device)
        for st in range(0,n,16384):
            en=min(n,st+16384);raw[st:en]=(x[mapping[st:en]]-c[le[st:en]])@cols
        if bits==16:rep=raw.half();hist={}
        else:rep,hist=encode(raw,bits)
        reps.append(rep);histograms.append(hist);del raw
    times['rotation_encoding_s']=sync_time()-phase;phase=sync_time()
    # beta_head uses the actual dequantized FP16 Stage 1 operand. beta_total
    # uses the full FP32 decoded representation, exactly as P0.6b.
    cp=[c.double()@v.double() for v in columns]
    active=2 if ds=='LAION' else 1
    cphead=c.double()@torch.cat(columns[:active],1).double()
    bh=torch.empty(n,device=x.device,dtype=torch.float16);bt=torch.empty_like(bh)
    for st in range(0,n,8192):
        en=min(n,st+8192);sl=slice(st,en);cc=c[le[sl]]
        cr=(cc.double()*(x[mapping[sl]]-cc).double()).sum(1)
        residual=cr.clone();head=[]
        for j,rep in enumerate(reps):
            if isinstance(rep,torch.Tensor):
                residual-=(cp[j][le[sl]]*rep[sl].double()).sum(1)
            else:
                residual-=(cp[j][le[sl]]*coordinates(rep,sl).double()).sum(1)*rep['scale'][sl].double()
            if j<active:head.append(decode(rep,sl).half())
        hh=torch.cat(head,1)
        bh[sl]=(cr-(cphead[le[sl]]*hh.double()).sum(1)).half();bt[sl]=residual.half()
    delta=(bt.float()-bh.float()).half()
    aux=bt if ds=='GIST' else delta
    times['beta_s']=sync_time()-phase;phase=sync_time()
    order=torch.argsort(le,stable=True);counts=torch.bincount(le,minlength=len(c))
    idx=dict(centers=c,center_norms=c.square().sum(1),p=pstar,
        offsets=torch.cat([torch.zeros(1,device=x.device,dtype=torch.long),counts.cumsum(0)]).int(),
        originals=order.int(),mapping=mapping,zeros=zeros,beta_head=bh[order].contiguous(),beta_aux=aux[order].contiguous())
    for j,rep in enumerate(reps):
        if isinstance(rep,torch.Tensor):idx['head']=rep[order].contiguous()
        else:idx['code'+str(j)]=rep['code'][order].contiguous();idx['scale'+str(j)]=rep['scale'][order].contiguous()
    times['layout_s']=sync_time()-phase
    times['encode_s']=times['rotation_encoding_s']+times['beta_s']
    times['total_s']=sync_time()-start
    # All audits below are outside the build window in the caller. Returning
    # temporary bt is a quality oracle, never resident-index storage.
    extra=dict(selection=selection,used_dims=DIMS[ds],used_bits=BITS[ds],
        selection_overridden_by_user_frozen_config=selection.get('dims')!=DIMS[ds] or selection.get('bits')!=BITS[ds],
        beta_mode='total' if ds=='GIST' else 'delta',rho_histograms=histograms,
        pca_eigenvalues=ev,reference_beta_total_unsorted=bt,
        beta_delta_unsorted=delta)
    return idx,mapping,zeros,times,extra
