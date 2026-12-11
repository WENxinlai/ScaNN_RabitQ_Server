"""Real packed codes, exhaustive 21-rho clipping, and sequential +/-1 CAQ."""
import torch
import torch.nn.functional as F

def pack(u,bits):
    assert bits in (2,4,8) and u.dtype==torch.uint8
    assert bits==8 or bool((u<2**bits).all())
    width=8//bits
    padded=F.pad(u,(0,(-u.shape[1])%width))
    out=torch.zeros((len(u),padded.shape[1]//width),device=u.device,dtype=torch.uint8)
    for i in range(width):out |= padded[:,i::width]<<(bits*i)
    return out

def unpack(code,bits,d):
    return torch.stack([(code>>(bits*i))&((1<<bits)-1) for i in range(8//bits)],-1).flatten(1)[:,:d]

def clip_block(x,bits):
    """Select cosine maximum. FP64 sufficient statistics resolve close 8-bit ties."""
    levels=2**bits;mid=(levels-1)/2
    maxabs=x.abs().amax(1);best=torch.full((len(x),),-1.,device=x.device,dtype=torch.float64)
    codes=torch.empty_like(x,dtype=torch.uint8);rho_index=torch.zeros(len(x),device=x.device,dtype=torch.int64)
    xd=x.double()
    for index in range(21):
        rho=.5+.025*index;delta=maxabs*(2*rho/levels)
        # Mid-rise decision boundaries at integer multiples of delta. Zero picks +0.5.
        u=(x/torch.where(delta>0,delta,torch.ones_like(delta))[:,None]).floor().add(levels//2).clamp(0,levels-1).byte()
        w=u.double()-mid;a=(w*xd).sum(1);b=w.square().sum(1)
        objective=a.square()/b
        better=objective>best
        codes=torch.where(better[:,None],u,codes);rho_index=torch.where(better,index,rho_index)
        best=torch.maximum(best,objective)
    w=codes.double()-mid;a=(w*xd).sum(1);b=w.square().sum(1);norm=xd.square().sum(1)
    factor=torch.where(a!=0,norm/a,0).float()
    return codes,factor,rho_index,a,b,norm

def caq(x,u,bits,rounds=4,stats=None):
    """Gauss-Seidel coordinate ascent: current, clipped -1, clipped +1 only."""
    mid=(2**bits-1)/2
    xt=x.T.contiguous();ut=u.T.contiguous()
    if stats is None:
        w=u.double()-mid;a=(w*x.double()).sum(1);b=w.square().sum(1);norm=x.double().square().sum(1)
    else:a,b,norm=(t.clone() for t in stats)
    history=[]
    for iteration in range(rounds):
        before=a.square()/b;changed=torch.zeros((),device=x.device,dtype=torch.int64)
        for j in range(x.shape[1]):
            old=ut[j].double();w=old-mid;v=xt[j].double()
            score=a.square()/b;step=torch.zeros_like(a)
            for direction in (-1,1):
                trial=(old+direction).clamp(0,2**bits-1)-old
                aa=a+trial*v;bb=b+2*w*trial+trial.square()
                candidate=torch.where(aa>=0,aa.square()/bb,torch.full_like(aa,-torch.inf))
                better=(aa>=0)&(candidate>score)
                step=torch.where(better,trial,step);score=torch.maximum(score,candidate)
            a=a+step*v;b=b+2*w*step+step.square()
            ut[j]=(old+step).byte();changed+=torch.count_nonzero(step)
        after=a.square()/b
        assert bool((after>=before-1e-10).all()),'CAQ direction objective decreased'
        history.append(dict(round=iteration+1,changed_coordinates=int(changed.item()),
                            minimum_objective_gain=float((after-before).min())))
    # Recompute statistics after the incremental search, then store one FP32 factor.
    result=ut.T.contiguous();factor=torch.empty(len(x),device=x.device)
    max_drift=0.
    for start in range(0,len(x),8192):
        xx=x[start:start+8192].double();ww=result[start:start+8192].double()-mid
        aa=(xx*ww).sum(1);nn=xx.square().sum(1)
        max_drift=max(max_drift,float((aa-a[start:start+len(aa)]).abs().max()))
        factor[start:start+len(aa)]=torch.where(aa!=0,nn/aa,0).float()
    return result,factor,dict(rounds=history,max_dot_increment_drift=max_drift)

def encode(x,bits,caq_rounds=0):
    codes=torch.empty_like(x,dtype=torch.uint8);factor=torch.empty(len(x),device=x.device)
    histogram=torch.zeros(21,device=x.device,dtype=torch.int64)
    stats=[torch.empty(len(x),device=x.device,dtype=torch.float64) for _ in range(3)] if caq_rounds else None
    for start in range(0,len(x),8192):
        u,s,r,a,b,n=clip_block(x[start:start+8192],bits);end=start+len(u)
        codes[start:end]=u;factor[start:end]=s;histogram+=torch.bincount(r,minlength=21)
        if stats is not None:
            for target,v in zip(stats,(a,b,n)):target[start:end]=v
    info=dict(rho_histogram=histogram.cpu().tolist(),rho_grid=[.5+.025*i for i in range(21)])
    if caq_rounds:
        codes,factor,info['caq']=caq(x,codes,bits,caq_rounds,stats)
    packed=pack(codes,bits)
    assert bool(torch.isfinite(factor).all())
    return dict(code=packed,factor=factor,bits=bits,d=x.shape[1]),info

def dot(q,rep,rows):
    w=unpack(rep['code'][rows],rep['bits'],rep['d']).float()-(2**rep['bits']-1)/2
    return (q*w).sum(1)*rep['factor'][rows]
