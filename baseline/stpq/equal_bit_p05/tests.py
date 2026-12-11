import argparse
import itertools
import numpy as np
import torch
from .common import *
from .codec import pack,unpack,clip_block,caq,dot
from baseline.stpq.equal_bit_offline.quantization import random_orthogonal

def run(device):
    configure();checks={}
    for bits in (2,4,8):
        width=8//bits
        values=torch.tensor(list(itertools.product(range(2**bits),repeat=width)),device=device,dtype=torch.uint8)
        assert torch.equal(unpack(pack(values,bits),bits,width),values)
        assert len(torch.unique(pack(values,bits)))==256
        for d in (1,3,7,31,33):
            u=(torch.arange(13*d,device=device).reshape(13,d)%(2**bits)).byte()
            assert torch.equal(unpack(pack(u,bits),bits,d),u)
    checks['all_packed_bytes_and_partial_dimensions']='pass'
    rng=np.random.default_rng(123)
    xn=rng.normal(size=(19,17)).astype('float32')*.03125;xn[0]=0
    x=torch.tensor(xn,device=device)
    for bits in (2,4,8):
        u,s,r,a,b,n=clip_block(x,bits);w=u.double()-(2**bits-1)/2
        # Independently enumerate rho candidates in NumPy, checking optimal objective.
        xx=xn.astype('float64');maximum=np.abs(xn).max(1);best=np.zeros(len(xn))
        for j in range(21):
            delta=maximum*np.float32(2*(.5+.025*j)/(2**bits))
            uu=np.clip(np.floor(xn/np.where(delta>0,delta,1)[:,None])+2**(bits-1),0,2**bits-1)
            ww=uu.astype('float64')-(2**bits-1)/2
            objective=(ww*xx).sum(1)**2/(ww*ww).sum(1)
            best=np.maximum(best,objective)
        np.testing.assert_allclose((a*a/b).cpu().numpy(),best,rtol=1e-11,atol=1e-12)
        identity=(w*s.double()[:,None]*x.double()).sum(1)
        assert torch.allclose(identity,n,rtol=1e-6,atol=1e-12)
        assert s[0]==0
        rep=dict(code=pack(u,bits),factor=s,bits=bits,d=x.shape[1])
        estimate=dot(x,rep,torch.arange(len(x),device=device))
        assert torch.allclose(estimate,x.square().sum(1),rtol=2e-6,atol=1e-8)
    checks['rho_grid_scalar_oracle_and_factor_identity']='pass'
    small=x[1:6,:9];initial,*_=clip_block(small,4)
    updated,factor,info=caq(small,initial,4,4)
    reference=initial.cpu().numpy().astype('int64');values=small.cpu().numpy().astype('float64')
    for _ in range(4):
        for j in range(9):
            for row in range(len(values)):
                def objective(u):
                    w=u.astype('float64')-7.5
                    return np.dot(w,values[row])**2/np.dot(w,w)
                old=reference[row].copy();best=objective(old);choice=old[j]
                for delta in (-1,1):
                    trial=old.copy();trial[j]=np.clip(trial[j]+delta,0,15);score=objective(trial)
                    if score>best:best=score;choice=trial[j]
                reference[row,j]=choice
    assert np.array_equal(updated.cpu().numpy(),reference)
    assert len(info['rounds'])==4
    checks['four_round_sequential_CAQ_scalar_oracle']='pass'
    p=random_orthogonal(64,device);head=p[:,:16]
    pp=torch.cat((head,p[:,16:32]@random_orthogonal(16,device),p[:,32:]@random_orthogonal(32,device)),1)
    orth=float((pp.double().T@pp.double()-torch.eye(64,device=device,dtype=torch.float64)).abs().max())
    assert orth<1e-5 and torch.equal(pp[:,:16],head)
    checks['orthogonality_and_E2_head_preservation']='pass'
    for ds in DATASETS:
        accepted,excluded=grid(ds)
        assert all(r['mem_ratio_vs_rabitq']<=1 for r in accepted)
        assert all(r['mem_ratio_vs_rabitq']>1 for r in excluded)
        assert len({r['config_id'] for r in accepted+excluded})==len(accepted)+len(excluded)
    checks['grid_unique_and_strict_budget']='pass'
    return dict(status='pass',device=device,tests=checks,orthogonality_max_error=orth,torch_version=torch.__version__)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cpu');a=ap.parse_args()
    result=run(a.device);dump(OUT/f'UNIT_TESTS_{a.device}.json',result);print(result,flush=True)
