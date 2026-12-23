"""Experimental Mode A entry point. Pass version='V0' for the original P6 encoder."""
from .common import *
from . import cuda
from baseline.stpq.p6_build_profile import stpq,native
from baseline.stpq.p6_build_profile.data import Context,inventory,query,maps
from baseline.stpq.p6_build_profile.instrument import stage,Recorder,Peak
from baseline.stpq.p6_3a_precision import quant
from baseline.stpq.p6_3a_precision.worker import load_data,project,Pairs,run_query,quality,overlap,search
from baseline.stpq.p6_3a_precision.analyze import ci
from functools import lru_cache
from types import SimpleNamespace
import torch

@lru_cache(None)
def tuning():
    v=locked('WIDTH_LOCK')
    assert v['binary']==sha(CACHE/'encoder.so')
    return v['widths']

def inputs(ds):
    i=locked()['inputs'][ds]
    c,q,g,pairs=load_data(ds,i)
    return SimpleNamespace(x=c.x,c=c.c,l=c.labels,p=c.p,q=q[:32].contiguous(),full=q,gt=g,pairs=pairs,ds=ds,meta=i)

def alloc(ctx,debug=False):
    n=len(ctx.mapping)
    def buf(*size,dt=torch.float32):return torch.empty(size,device='cuda',dtype=dt)
    h,m,f=ctx.shape
    return dict(head=buf(n,h,dt=torch.half),mid=buf(n,m,dt=torch.uint8),far=buf(n,f//2,dt=torch.uint8),
                scale_mid=buf(n),scale_far=buf(n),bh=buf(n,dt=torch.half),bt=buf(n,dt=torch.half),bd=buf(n,dt=torch.half),
                winners=[buf(n,dt=torch.uint8) if debug else None for _ in range(2)])

def init(c,ds,version):
    c.shape=DIMS[ds]
    c.ds=ds
    c.layout=2 if version=='V5G' else int(version in ['V5S','V41',*EXTRA])
    c.inv=None
    if c.layout==1:
        c.inv=torch.empty_like(c.order)
        c.inv[c.order]=torch.arange(len(c.order),device='cuda')
    return c

def source_order(c,o):
    return o[c.inv if c.inv is not None else torch.argsort(c.order)] if c.layout else o

def assembled(c,o,cols,restore=False):
    def get(k):
        return source_order(c,o[k]) if restore else o[k]
    head=get('head')
    reps=[head]+[dict(code=get(k),scale=get('scale_'+k),d=d,bits=b) for k,d,b in zip(['mid','far'],c.shape[1:],[8,4])]
    return dict(head=head,p=o['p'],cols=cols,reps=reps,**{k:get(k) for k in ['bh','bt','bd']})

def layout(c,v,o,cols,rec=None):
    with stage(rec,'final_layout_and_initialization'):
        if v=='V0':return stpq.layout(c,config(c.ds),o,c.ds)
        if not c.layout:return stpq.layout(c,config(c.ds),assembled(c,o,cols),c.ds)
        return dict(centers=c.c,center_norms=c.c.square().sum(1),dh=c.shape[0],offsets=c.offsets,originals=c.order.int(),
                    mapping=c.mapping,zeros=c.zeros,beta_head=o['bh'],beta_aux=o['bt' if c.ds=='GIST' else 'bd'],
                    backend='production_a' if c.ds in ('GIST','COHERE') else 'packed',
                    **{k:o[k] for k in ['head','mid','far','scale_mid','scale_far','p']})

def legacy_part(x,b,key,code,scale,win,rec):
    for s in range(0,len(x),8192):
        sl=slice(s,s+8192)
        with stage(rec,f'search_{b}bit'):
            u,a,j,*_=quant.choose(x[sl],b,key,1)
            if win is not None:win[sl]=j
        with stage(rec,'legacy_pack'):
            code[sl]=quant.pack(u,b)
            scale[sl]=a
    assert torch.isfinite(scale).all()

def original_bias(c,cols,o,cr,rec):
    with stage(rec,'legacy_beta'):
        z=assembled(c,o,cols)
        # Preserve P11 operation order, including the rounded FP16 head.
        cp=c.c@cols[0]
        for s in range(0,len(cr),8192):
            sl=slice(s,s+8192)
            cr[sl]-=(cp[c.lenc[sl]]*o['head'][sl].float()).sum(1)
        terms=[quant.cross(c,cols[j],z['reps'][j],1) for j in [1,2]]
        o.update(quant.bias(cr,*terms))

def encode(c,cols,v,checks,rec=None,debug=False,pre=None):
    if v=='V0':return stpq.encode_all(c,config(c.ds),cols,rec,checks)
    assert v in VERS+EXTRA+['PT41','PTR3set','PTR2.6']
    fused=bool(c.layout) or v=='V4'
    n=len(c.mapping)
    assert c.x.dtype==c.c.dtype==torch.float32 and c.c.shape==(2000,sum(c.shape))
    assert c.lenc.dtype==torch.long and c.lenc.is_contiguous()
    with stage(rec,'allocation'):
        o=pre if pre is not None else alloc(c,debug)
        flag=torch.zeros(1,device='cuda',dtype=torch.int32)
        cr=torch.empty(n,device='cuda')
        terms=[torch.empty_like(cr) for _ in cols] if fused else [None]*3
    with stage(rec,'bias_original_cross_term'):
        for s in range(0,n,16384):
            sl=slice(s,s+16384)
            center=c.c[c.lenc[sl]]
            cr[sl]=(center*(c.x[c.mapping[sl]]-center)).sum(1)
    for j,(name,b,col) in enumerate(zip(['head','mid','far'],[16,8,4],cols)):
        with stage(rec,'projection_'+name):
            raw=project(c,col)
        if not j and not fused:
            with stage(rec,'head_fp16'):o['head'].copy_(raw)
        elif v.startswith('PT') or v=='V1':
            key='G41' if v=='PT41' else ('M1' if j==1 else ('CF' if v=='V1' else v[2:]))
            legacy_part(raw,b,key,o[name],o['scale_'+name],o['winners'][j-1],rec)
        else:
            with stage(rec,'center_projection'):
                cp=c.c@col if fused else None
            policy=1 if v=='V41' else (EXTRA.index(v)+2 if v in EXTRA and b==4 else 0)
            w=tuning().get(str(raw.shape[1])+'_'+str(b),1)
            if v=='V2':
                tmp=torch.empty((8192,raw.shape[1]),device='cuda',dtype=torch.int16)
                for s in range(0,n,8192):
                    sl=slice(s,s+8192)
                    tile=tmp[:len(raw[sl])]
                    with stage(rec,'cuda_select_'+name):
                        cuda.run(raw[sl],b,tile,o['scale_'+name][sl],flag,w=w,win=o['winners'][j-1][sl] if debug else None)
                    with stage(rec,'legacy_pack'):o[name][sl]=quant.pack(tile,b)
                del tmp
            else:
                with stage(rec,'fused_'+name):
                    cuda.run(raw,b,o[name],o.get('scale_'+name),flag,cp=cp,labels=c.lenc,order=c.order,inv=c.inv,
                             layout=c.layout,policy=policy,term=terms[j],win=o['winners'][j-1] if j else None,w=w)
        del raw
    with stage(rec,'transform_assembly'):
        o['p']=torch.cat(cols,1)
    if checks:
        with stage(rec,'aux_orthogonality_check'):
            p=o['p'].double()
            assert float((p.T@p-torch.eye(c.d,device='cuda')).abs().max())<1e-5
    if fused:
        with stage(rec,'finish_beta'):
            cuda.finish(c.order if c.layout else None,cr,terms,[o['bh'],o['bt'],o['bd']],flag)
    else:original_bias(c,cols,o,cr,rec)
    with stage(rec,'check_flag'):
        if flag.item():raise FloatingPointError(int(flag))
    if checks:
        with stage(rec,'aux_transform_hash'):o['digest']=ah(o['p'].cpu().numpy())
    return o

def release():
    gc.collect()
    torch.cuda.empty_cache()

def build_fixed(inp,version,debug=False):
    c=init(Context(inp.x,inp.c,inp.l,inp.p),inp.ds,version)
    cols=stpq.parameters(c,config(inp.ds))
    o=encode(c,cols,version,False,debug=debug)
    idx=layout(c,version,o,cols)
    return c,cols,o,idx
