"""Independent algebra and exhaustive small candidate reference checks."""
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from baseline.rabitq_comparison.common import dump
from baseline.query_quantization_ablation.pipeline import build as tcr_build,query,original,backend,operands
from .adapter import build,native
from .compile import RUN

def audit_encoder(aux,x,c,l,sample):
    # FP64 CPU audit independent of the CUDA adapter and query scoring code.
    take=lambda t:t.detach().cpu().numpy().astype(np.float64)
    p=take(aux['p']);ids=sample.cpu().numpy()
    xx=take(x[sample]);cc=take(c[l[sample]])
    xx=np.pad(xx,((0,0),(0,len(p)-xx.shape[1])));cc=np.pad(cc,((0,0),(0,len(p)-cc.shape[1])))
    residual=(xx-cc)@p;norm=np.linalg.norm(residual,axis=1);valid=norm>1e-7
    y=take(aux['codes'][sample])-127.5
    g=np.sum(y*residual,axis=1)/np.maximum(norm,1e-30)
    factors=take(aux['factors'][sample]);scales=take(aux['scales'][sample])
    expected=np.divide(-2*norm,g,out=np.zeros_like(norm),where=valid)
    relative=np.abs(factors[:,1]-expected)/np.maximum(np.abs(expected),1e-8)
    expected_add=norm**2+np.divide(2*norm*np.sum((cc@p)*y,axis=1),g,out=np.zeros_like(norm),where=valid)
    orth=float(np.abs(p.T@p-np.eye(len(p))).max())
    assert orth<3e-5 and np.max(relative[valid])<.005
    assert np.max(np.abs(expected_add[valid]-factors[valid,0]))<.005
    assert np.isfinite(factors).all() and np.isfinite(scales).all()
    assert (g[valid]>0).all()
    return dict(status='passed',sample_count=len(ids),orthogonality_max_error=orth,
        native_factor_max_relative_error=float(relative[valid].max()),
        native_add_max_error=float(np.abs(expected_add[valid]-factors[valid,0]).max()),
        direction_alignment_mean=float(np.mean(g[valid]/np.linalg.norm(y[valid],axis=1))),
        zero_residual_count=int((~valid).sum()))

def oracle(b,q,ids,scores,clusters):
    # Exact dense scoring of the kernel's stored FP16 operands and factors.
    qr=operands(b,q,'quantized').float()
    bias=(qr.half().sum(1,keepdim=True)*127.5).half().float()
    coarse=qr.half()@b.centers.T
    errors=[];missed=[]
    inverse=torch.empty_like(b.ids);inverse[b.ids]=torch.arange(len(b.ids),device='cuda')
    for j in range(len(q)):
        pos=torch.nonzero(torch.isin(b.assignments[b.ids],clusters[j].long())).flatten()
        dot=b.codes[pos].float()@qr[j]
        cs=coarse[j,b.assignments[b.ids[pos]]].float()
        ref=cs+b.scales[pos].float()*(dot-bias[j])*b.norms[pos].float()
        rp=inverse[ids[j].long()]
        actual=coarse[j,b.assignments[ids[j].long()]].float()+b.scales[rp].float()*((b.codes[rp].float()*qr[j]).sum(1)-bias[j])*b.norms[rp].float()
        errors.append(float((actual-scores[j]).abs().max()))
        missed.append(float((ref.topk(10).values[-1]-actual.min()).clamp_min(0)))
        assert torch.isin(ids[j].long(),b.ids[pos]).all()
    assert max(errors)<3e-5 and max(missed)<3e-5,(max(errors),max(missed))
    return dict(score_max_error=max(errors),top10_boundary_max_loss=max(missed))

def main():
    torch.set_num_threads(8);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for d in (128,200):
        torch.manual_seed(100)
        x=F.normalize(torch.randn(521,d,device='cuda'),dim=1);c=F.normalize(torch.randn(17,d,device='cuda'),dim=1)
        l=torch.arange(521,device='cuda')%15;x[0]=c[0]
        b=tcr_build(x,c,l)
        for fast in (False,True):
            z,aux=build(b,x,c,fast)
            row=dict(d=d,fast=fast,algebra=audit_encoder(aux,x,c,l,torch.arange(len(x),device='cuda')),queries=[])
            # Perturbation negative control must fail the independent factor check.
            broken=dict(aux);broken['factors']=aux['factors'].clone();broken['factors'][1:,1]*=1.1
            try:audit_encoder(broken,x,c,l,torch.arange(len(x),device='cuda'))
            except AssertionError:row['negative_factor_control']=True
            else:raise AssertionError('Factor audit failed to detect intentional corruption')
            q=F.normalize(torch.randn(67,d,device='cuda'),dim=1)
            for batch in (1000,10000):
                v=backend('SIFT' if d==128 else 'T2I',batch)
                for topc in (3,17):
                    ids,scores,clusters=query(z,q,'quantized',v,topc,d==128,details=True)
                    rec=oracle(z,q,ids,scores,clusters)
                    oi,os=original(z,q,v,topc,d==128)
                    assert torch.equal(ids,oi) and torch.equal(scores,os)
                    assert (ids.sort(1).values[:,1:]!=ids.sort(1).values[:,:-1]).all()
                    row['queries'].append(dict(backend=v,top_c=topc,production_equal=True,**rec))
            rows.append(row)
        # Native rotator matches exported matrix, including its orientation.
        D=b.dim;xp=F.pad(x,(0,D-d));cp=F.pad(c,(0,D-d))
        _,_,p,rotated=native(xp,cp,l,False,True)
        assert torch.allclose(rotated,xp@p,atol=3e-6,rtol=1e-5)
    dump(RUN/'CORRECTNESS.json',dict(status='passed',cases=rows,native_rotation_checked=True,
        note='Includes empty clusters, zero residual, candidate/query tails and corruption negative control.'))
    print('CORRECTNESS PASSED',flush=True)
if __name__=='__main__':main()
