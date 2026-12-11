"""Compact arbitrary 2..10-bit streams and 41-rho half-integer LS quantization."""
import torch
import torch.nn.functional as F

def pack(u,bits):
    assert 2<=bits<=10 and u.dtype in (torch.int16,torch.int32,torch.int64)
    assert bool(((u>=0)&(u<(1<<bits))).all())
    n,d=u.shape
    groups=F.pad(u.int(),(0,(-d)%8)).reshape(n,-1,8)
    out=torch.zeros((n,groups.shape[1],bits),device=u.device,dtype=torch.int32)
    for i in range(8):
        start=i*bits;byte=start//8;value=groups[:,:,i]<<(start%8)
        for extra in range(3):
            if byte+extra<bits:out[:,:,byte+extra] |= (value>>(extra*8))&255
    return out.flatten(1)[:,:((d*bits+7)//8)].byte().contiguous()

def unpack(code,bits,d):
    padded=F.pad(code,(0,2)).int();j=torch.arange(d,device=code.device)*bits
    byte=j//8;shift=j%8
    value=padded[:,byte]|(padded[:,byte+1]<<8)|(padded[:,byte+2]<<16)
    return ((value>>shift)&((1<<bits)-1)).short()

def clip_block(x,bits):
    levels=1<<bits;mid=(levels-1)/2
    maximum=x.abs().amax(1);xd=x.double()
    best=torch.full((len(x),),-1.,device=x.device,dtype=torch.float64)
    code=torch.zeros_like(x,dtype=torch.int16);rho=torch.zeros(len(x),device=x.device,dtype=torch.int64)
    for j in range(41):
        ratio=.55+.45*j/40;delta=maximum*(2*ratio/levels)
        u=(x/torch.where(delta>0,delta,torch.ones_like(delta))[:,None]).floor().add(levels//2).clamp(0,levels-1).short()
        w=u.double()-mid;a=(w*xd).sum(1);b=w.square().sum(1);objective=a.square()/b
        better=objective>best;code=torch.where(better[:,None],u,code);rho=torch.where(better,j,rho)
        best=torch.maximum(best,objective)
    w=code.double()-mid;scale=((w*xd).sum(1)/w.square().sum(1)).float()
    return code,scale,rho

def encode(x,bits):
    n,d=x.shape;packed=torch.empty((n,(d*bits+7)//8),device=x.device,dtype=torch.uint8)
    scale=torch.empty(n,device=x.device);hist=torch.zeros(41,device=x.device,dtype=torch.int64)
    for start in range(0,n,8192):
        u,a,r=clip_block(x[start:start+8192],bits);end=start+len(u)
        packed[start:end]=pack(u,bits);scale[start:end]=a;hist+=torch.bincount(r,minlength=41)
    assert bool(torch.isfinite(scale).all())
    return dict(code=packed,scale=scale,bits=bits,d=d),dict(rho_histogram=hist.cpu().tolist(),rho_grid=[.55+.45*j/40 for j in range(41)])

def coordinates(rep,rows):
    return unpack(rep['code'][rows],rep['bits'],rep['d']).float()-((1<<rep['bits'])-1)/2

def dot(q,rep,rows):return (q*coordinates(rep,rows)).sum(1)*rep['scale'][rows]

def decode(rep,rows):
    if isinstance(rep,torch.Tensor):return rep[rows].float()
    return coordinates(rep,rows)*rep['scale'][rows,None]
