"""Actual packed integer representations, FP16 parameters, FP32 arithmetic."""
import math
import torch
import torch.nn.functional as F

def pack4(code):
    assert code.dtype==torch.uint8 and bool((code<=15).all())
    if code.shape[1]%2:code=F.pad(code,(0,1))
    return (code[:,0::2] | (code[:,1::2]<<4)).contiguous()

def unpack4(packed,d):
    return torch.stack((packed&15,packed>>4),dim=-1).flatten(1)[:,:d]

def encode_block(x,kind,group,bits):
    n,d=x.shape;g=(d+group-1)//group
    z=F.pad(x,(0,g*group-d)).reshape(n,g,group)
    valid=torch.arange(g*group,device=x.device).reshape(g,group)<d
    if kind.startswith('sym'):
        limit=2**(bits-1)-1
        maxabs=z.abs().amax(-1);scale=(maxabs/limit).half()
        scale=torch.where((scale==0)&(maxabs>0),torch.full_like(scale,2**-24),scale)
        raw=(z/torch.where(scale>0,scale,torch.ones_like(scale)).float()[...,None]).round().clamp(-limit,limit)
        # Unsigned nibble slots for signed 15-level codes; int8 for 255-level codes.
        codes=(raw+7).to(torch.uint8) if bits==4 else raw.to(torch.int8)
        offset=None
    elif kind.startswith('midrise'):
        mid=(2**bits-1)/2
        maxabs=z.abs().amax(-1);scale=(maxabs/mid).half()
        scale=torch.where((scale==0)&(maxabs>0),torch.full_like(scale,2**-24),scale)
        codes=(z/torch.where(scale>0,scale,torch.ones_like(scale)).float()[...,None]+mid).round().clamp(0,2**bits-1).to(torch.uint8)
        offset=None
    elif kind=='asym16':
        lo=z.masked_fill(~valid,float('inf')).amin(-1)
        hi=z.masked_fill(~valid,-float('inf')).amax(-1)
        offset=lo.half();scale=((hi-lo)/15).half()
        scale=torch.where((scale==0)&(hi>lo),torch.full_like(scale,2**-24),scale)
        codes=((z-offset.float()[...,None])/torch.where(scale>0,scale,torch.ones_like(scale)).float()[...,None]).round().clamp(0,15).to(torch.uint8)
    else:raise ValueError(kind)
    codes=codes.flatten(1)[:,:d].contiguous()
    if bits==4:codes=pack4(codes)
    return codes,scale,offset

def decode_block(code,scale,offset,kind,group,bits,d):
    raw=(unpack4(code,d) if bits==4 else code).float()
    s=scale.float().repeat_interleave(group,dim=1)[:,:d]
    if kind.startswith('sym'):
        if bits==4:raw=raw-7
        y=raw*s
    elif kind.startswith('midrise'):y=(raw-(2**bits-1)/2)*s
    else:y=raw*s+offset.float().repeat_interleave(group,dim=1)[:,:d]
    return y.half()

def encode_matrix(x,kind,group,bits):
    n,d=x.shape
    codes=torch.empty((n,(d+1)//2 if bits==4 else d),device=x.device,
                      dtype=torch.int8 if kind=='sym255' else torch.uint8)
    scales=torch.empty((n,math.ceil(d/group)),device=x.device,dtype=torch.half)
    offsets=torch.empty_like(scales) if kind=='asym16' else None
    for st in range(0,n,16384):
        code,s,o=encode_block(x[st:st+16384],kind,group,bits)
        codes[st:st+len(code)]=code;scales[st:st+len(code)]=s
        if offsets is not None:offsets[st:st+len(code)]=o
    return dict(code=codes,scale=scales,offset=offsets,kind=kind,group=group,bits=bits,d=d)

def decode(rep,rows=None):
    if isinstance(rep,torch.Tensor):return rep if rows is None else rep[rows]
    take=lambda v:v if rows is None else v[rows]
    return decode_block(take(rep['code']),take(rep['scale']),
                        None if rep['offset'] is None else take(rep['offset']),
                        rep['kind'],rep['group'],rep['bits'],rep['d'])

def decode_all(rep):
    if isinstance(rep,torch.Tensor):return rep
    out=torch.empty((len(rep['code']),rep['d']),dtype=torch.half,device=rep['code'].device)
    for st in range(0,len(out),16384):out[st:st+16384]=decode(rep,slice(st,st+16384))
    return out

def alpha_coefficients(raw,rep):
    out=torch.empty(len(raw),device=raw.device,dtype=torch.half)
    for st in range(0,len(raw),16384):
        y=decode(rep,slice(st,st+16384)).float()
        den=y.square().sum(1);num=(y*raw[st:st+len(y)]).sum(1)
        a=torch.where(den>0,num/den.clamp_min(torch.finfo(torch.float32).tiny),0)
        out[st:st+len(y)]=a.half()
    assert bool(torch.isfinite(out).all())
    return out

def random_orthogonal(d,device):
    gen=torch.Generator(device='cpu').manual_seed(100)
    a=torch.randn(d,d,generator=gen,dtype=torch.float64).to(device)
    q,r=torch.linalg.qr(a)
    signs=torch.where(r.diag()<0,-1.,1.)
    return (q*signs[None]).float()

def transform(p,dh,rotation):
    out=p.clone()
    if rotation in ('tail','both'):out[:,dh:]=p[:,dh:]@random_orthogonal(p.shape[0]-dh,p.device)
    if rotation=='both':out[:,:dh]=p[:,:dh]@random_orthogonal(dh,p.device)
    error=float((out.double().T@out.double()-torch.eye(len(p),device=p.device,dtype=torch.float64)).abs().max())
    assert error<1e-5,error
    return out,error

def representation(rot,cfg):
    h=cfg['dh']
    head=rot[:,:h].half().contiguous() if cfg['head_kind']=='fp16' else encode_matrix(
        rot[:,:h],cfg['head_kind'],cfg['head_group'] or h,8)
    tail=encode_matrix(rot[:,h:],cfg['tail_kind'],cfg['tail_group'],cfg['tail_bits'])
    alpha=alpha_coefficients(rot[:,h:],tail) if cfg['alpha'] else None
    return dict(head=head,tail=tail,alpha=alpha)

def inventory(rep,cfg,n_total,n_encoded,d,k):
    rows=[]
    def add(name,v):
        if v is not None:rows.append(dict(name=name,bytes=v.numel()*v.element_size()))
    for name in ('head','tail'):
        v=rep[name]
        if isinstance(v,torch.Tensor):add(name,v)
        else:
            add(name,v['code']);add(name+'_scales',v['scale']);add(name+'_offsets',v['offset'])
    add('tail_alpha',rep['alpha'])
    # Exact allocation shapes of prior query-required inventory, not working copies.
    for name,size in dict(originals=n_encoded*4,offsets=(k+1)*4,centers=k*d*4,
                          center_norms=k*4,rotation=d*d*4,
                          physical_to_original=n_encoded*8,zero_ids=(n_total-n_encoded)*8).items():
        rows.append(dict(name=name,bytes=size))
    expected_tail=n_encoded*((d-cfg['dh']+1)//2 if cfg['tail_bits']==4 else d-cfg['dh'])
    assert next(r['bytes'] for r in rows if r['name']=='tail')==expected_tail
    total=sum(r['bytes'] for r in rows)
    code_bpd=( (16 if cfg['head_kind']=='fp16' else 8)*cfg['dh']+cfg['tail_bits']*(d-cfg['dh']) )/d
    return rows,dict(resident_bytes=total,resident_mib=total/2**20,
        effective_bits_per_dim=total*8/(n_total*d),code_bits_per_dim=code_bpd)
