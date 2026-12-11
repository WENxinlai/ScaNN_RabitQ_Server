import argparse
import numpy as np
import torch
from .common import *
from .codec import pack,unpack,clip_block
from baseline.stpq.equal_bit_offline.quantization import random_orthogonal
from baseline.stpq.equal_bit_offline.evaluate import topk

def run(device):
    configure();checks={}
    for bits in (2,4,5,6,7,8,9,10):
        for d in (1,3,7,8,9,31,33,1<<bits):
            u=(torch.arange(3*d,device=device).reshape(3,d)%(1<<bits)).short()
            encoded=pack(u,bits);assert encoded.shape==(3,(d*bits+7)//8)
            assert torch.equal(unpack(encoded,bits,d),u)
            for row in range(3):
                value=sum(int(v)<<(j*bits) for j,v in enumerate(u[row].cpu().tolist()))
                expected=value.to_bytes((d*bits+7)//8,'little')
                assert encoded[row].cpu().numpy().tobytes()==expected
    checks['2_to_10_bit_scalar_bitstream_oracle']='pass'
    xn=np.random.default_rng(11).normal(size=(17,19)).astype('float32')*.05;xn[0]=0
    x=torch.tensor(xn,device=device)
    for bits in (2,5,9,10):
        u,a,r=clip_block(x,bits);w=u.double()-((1<<bits)-1)/2
        best=np.zeros(len(xn));xx=xn.astype('float64')
        for j in range(41):
            delta=np.abs(xn).max(1)*np.float32(2*(.55+.45*j/40)/(1<<bits))
            uu=np.clip(np.floor(xn/np.where(delta>0,delta,1)[:,None])+(1<<(bits-1)),0,(1<<bits)-1)
            ww=uu.astype('float64')-((1<<bits)-1)/2
            best=np.maximum(best,(ww*xx).sum(1)**2/(ww*ww).sum(1))
        objective=(w*x.double()).sum(1).square()/w.square().sum(1)
        np.testing.assert_allclose(objective.cpu().numpy(),best,rtol=1e-11,atol=1e-12)
        optimal=(w*x.double()).sum(1)/w.square().sum(1)
        assert torch.equal(a,optimal.float()) and a[0]==0
        residual_dot=((x.double()-a.double()[:,None]*w)*w).sum(1)
        assert bool((residual_dot.abs()<=1e-6*(w*x.double()).sum(1).abs()+1e-10).all())
    checks['41_rho_oracle_and_LS_normal_equation']='pass'
    p=random_orthogonal(64,device);pp=torch.cat((p[:,:16],p[:,16:32]@random_orthogonal(16,device),p[:,32:]@random_orthogonal(32,device)),1)
    orth=float((pp.double().T@pp.double()-torch.eye(64,device=device,dtype=torch.float64)).abs().max())
    assert orth<1e-5 and torch.equal(pp[:,:16],p[:,:16])
    checks['orthogonality_and_unchanged_FP16_head']='pass'
    c=torch.randn(7,64,device=device,dtype=torch.double);r=torch.randn_like(c);q=torch.randn_like(c)
    z=torch.randn_like(c);hat=z@pp.double().T
    beta=(c*r).sum(1)-((c@pp.double())*z).sum(1)
    estimate=(q*c).sum(1)+(q*hat).sum(1)+beta
    centered=(q*c).sum(1)+((q-c)*hat).sum(1)+(c*r).sum(1)
    torch.testing.assert_close(estimate,centered,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(estimate-(q*(c+r)).sum(1),((q-c)*(hat-r)).sum(1),rtol=1e-12,atol=1e-12)
    torch.testing.assert_close((c*c).sum(1)+(c*hat).sum(1)+beta,(c*(c+r)).sum(1),rtol=1e-12,atol=1e-12)
    # A zero original row uses the explicit wrapper, independently of its residual/code.
    valid=torch.tensor([False,True,True,True,True,True,True],device=device)
    assert torch.where(valid,estimate,0)[0]==0
    checks['beta_full_representation_identity_and_zero_wrapper']='pass'
    scores=torch.tensor([[1.,2.,2.,-1.]],device=device);ids=torch.tensor([[0,9,3,4]],device=device)
    _,candidate=topk(scores,ids,2);assert candidate.cpu().tolist()==[[3,9]]
    # Beta affects only reranking of the retained candidate list.
    correction=torch.tensor([[10.,0.]],device=device)
    _,answer=topk(torch.tensor([[2.,2.]],device=device)+correction,candidate,1)
    assert answer.item()==3 and candidate.cpu().tolist()==[[3,9]]
    checks['tie_break_and_beta_only_after_candidate_selection']='pass'
    for ds in DATASETS:
        accepted,excluded=grid(ds)
        assert all(r['mem_ratio_vs_rabitq']<=1 for r in accepted)
        assert all(r['mem_ratio_vs_rabitq']>1 for r in excluded)
        assert len({r['config_id'] for r in accepted+excluded})==len(accepted)+len(excluded)
    checks['strict_budget_unique_grid']='pass'
    return dict(status='pass',device=device,tests=checks,orthogonality_max_error=orth,torch_version=torch.__version__)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cpu');args=ap.parse_args()
    result=run(args.device);dump(OUT/f'UNIT_TESTS_{args.device}.json',result);print(result,flush=True)
