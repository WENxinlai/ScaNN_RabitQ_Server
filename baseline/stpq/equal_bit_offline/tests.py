"""Small correctness tests; CPU first, same tests on the selected idle GPU."""
import argparse
import numpy as np
import torch
from .common import configure,dump,OUT
from .quantization import *
from .evaluate import topk,route_layout

def run(device):
    configure();results={}
    def passed(name):results[name]='pass'
    for d in (1,2,3,31,32,33,64,97):
        x=(torch.arange(16*d,device=device).reshape(16,d)%16).byte()
        packed=pack4(x)
        assert packed.shape==(16,(d+1)//2)
        assert torch.equal(unpack4(packed,d),x)
    pairs=torch.cartesian_prod(torch.arange(16),torch.arange(16)).byte().to(device)
    assert torch.equal(unpack4(pack4(pairs),2),pairs)
    passed('nibble_all_256_pairs_and_odd_dimensions')
    for kind,bits in [('sym15',4),('midrise16',4),('asym16',4),('sym255',8),('midrise256',8)]:
        for g in (32,64):
            x=torch.randn(9,67,device=device)*.1
            x[0]=0;x[1]=-.25;x[2]=.125;x[3]=1e-9
            rep=encode_matrix(x,kind,g,bits);y=decode(rep)
            assert y.dtype==torch.float16 and torch.isfinite(y).all()
            assert (y[0]==0).all()
            code=unpack4(rep['code'],67) if bits==4 else rep['code']
            scalar=torch.empty_like(x)
            for j in range(67):
                s=rep['scale'][:,j//g].float();u=code[:,j].float()
                if kind.startswith('sym'):scalar[:,j]=(u-(7 if bits==4 else 0))*s
                elif kind.startswith('midrise'):scalar[:,j]=(u-(2**bits-1)/2)*s
                else:scalar[:,j]=u*s+rep['offset'][:,j//g].float()
            assert torch.equal(y,scalar.half())
            if kind=='asym16':assert torch.equal(y[1],x[1].half())
    passed('quantizer_scalar_decode_zero_constant_partial_groups')
    from baseline.stpq.decoupled_v2 import quantize
    x=torch.randn(19,96,device=device)*.03
    old,code,scale=quantize(x,8);rep=encode_matrix(x,'sym255',32,8)
    assert torch.equal(rep['code'],code.reshape(19,-1))
    assert torch.equal(rep['scale'],scale) and torch.equal(decode(rep),old)
    passed('frozen_int8_matches_existing_quantizer_bitwise')
    p=random_orthogonal(67,device)
    for mode in ('none','tail','both'):
        pp,error=transform(p,19,mode);assert error<1e-5
        if mode=='tail':assert torch.equal(p[:,:19],pp[:,:19])
    passed('block_rotation_orthogonality_and_head_invariance')
    x=torch.randn(13,67,device=device);x[0]=0
    rep=encode_matrix(x,'sym15',32,4);y=decode(rep).float();a=alpha_coefficients(x,rep)
    assert a[0]==0
    assert bool((((x-a[:,None].float()*y)**2).sum(1) <= ((x-y)**2).sum(1)+1e-5).all())
    passed('alpha_zero_and_least_squares')
    score=torch.tensor([[2.,2.,1.,2.],[-3.,0.,-3.,0.]],device=device)
    ids=torch.tensor([[7,2,3,1],[8,6,3,2]],device=device)
    s,i=topk(score,ids,2)
    assert i.cpu().tolist()==[[1,2],[2,6]]
    s,i=topk(score[:,:1],ids[:,:1],3);assert i[:,1:].eq(-1).all()
    passed('topk_ties_and_padding')
    # Independent scalar oracle for local-K -> global-R -> tail reranking.
    rng=np.random.default_rng(7);h=rng.normal(size=(4,3,5)).astype('float32');t=rng.normal(size=h.shape).astype('float32')
    candidates=[]
    for c in range(3):
        _,ix=topk(torch.tensor(h[:,c],device=device),torch.arange(c*5,c*5+5,device=device)[None],2)
        candidates.append(ix)
    ci=torch.cat(candidates,1);hf=torch.tensor(h.reshape(4,-1),device=device)
    hs,ci=topk(hf.gather(1,ci),ci,4)
    tf=torch.tensor(t.reshape(4,-1),device=device)
    _,final=topk(hs+tf.gather(1,ci),ci,2)
    for q in range(4):
        chosen=sum([sorted(range(c*5,c*5+5),key=lambda i:(-h[q].flat[i],i))[:2] for c in range(3)],[])
        chosen=sorted(chosen,key=lambda i:(-h[q].flat[i],i))[:4]
        expected=sorted(chosen,key=lambda i:(-float(h[q].flat[i]+t[q].flat[i]),i))[:2]
        assert final[q].cpu().tolist()==expected
    passed('two_stage_independent_scalar_oracle')
    routes={2:np.array([[3,0],[1,2]]),3:np.array([[0,1,2],[3,2,0]])}
    ranks,slots,width=route_layout(routes,4)
    assert width==4
    for tc,ids in routes.items():
        for q in range(2):
            for j in range(tc):assert ranks[ids[q,j],q]==slots[tc][q,j]
    passed('non_nested_routes_union_preserves_each_budget')
    return dict(status='pass',device=device,tests=results,torch_version=torch.__version__)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cpu');args=ap.parse_args()
    result=run(args.device);dump(OUT/('UNIT_TESTS_'+args.device+'.json'),result);print(result,flush=True)
