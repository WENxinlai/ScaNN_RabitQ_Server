"""Operation-equivalent measurement copy; original CUDA and codec remain frozen."""
from .common import *
from .data import Context,inventory
from .instrument import stage
import torch
from baseline.stpq.equal_bit_offline.quantization import random_orthogonal
from baseline.stpq.equal_bit_p06.codec import encode,decode,coordinates,pack
def pca(ctx,rec=None):
 with stage(rec,'pca_sample_residual'):
  ids=ctx.mapping[np.random.default_rng(100).choice(len(ctx.mapping),100000,replace=False)];z=(ctx.x[ids]-ctx.c[ctx.labels[ids]]).double()
 with stage(rec,'pca_second_moment'):cov=z.T@z/len(z)
 with stage(rec,'pca_eigendecomposition'):ev,p=torch.linalg.eigh(cov);ctx.p=p.flip(1).float()
 return ctx.p
def parameters(ctx,cfg,rec=None):
 cols=[];lo=0
 for w,b in zip(cfg['dims'],cfg['bits']):
  with stage(rec,'rotation_matrix_generation'):
   col=ctx.p[:,lo:lo+w].clone();lo+=w
   if b!=16:col=col@random_orthogonal(w,'cuda')
   cols.append(col)
 return cols
def profiled_encode(x,bits,rec):
 n,d=x.shape
 with stage(rec,'code_output_allocation'):
  packed=torch.empty((n,(d*bits+7)//8),device='cuda',dtype=torch.uint8);scale=torch.empty(n,device='cuda');hist=torch.zeros(41,device='cuda',dtype=torch.int64)
 for start in range(0,n,8192):
  v=x[start:start+8192];levels=1<<bits;mid=(levels-1)/2
  with stage(rec,f'search_{bits}bit'):
   maximum=v.abs().amax(1);xd=v.double();best=torch.full((len(v),),-1.,device='cuda',dtype=torch.float64);code=torch.zeros_like(v,dtype=torch.int16);rho=torch.zeros(len(v),device='cuda',dtype=torch.int64)
   for j in range(41):
    ratio=.55+.45*j/40;delta=maximum*(2*ratio/levels)
    u=(v/torch.where(delta>0,delta,torch.ones_like(delta))[:,None]).floor().add(levels//2).clamp(0,levels-1).short()
    w=u.double()-mid;a=(w*xd).sum(1);b=w.square().sum(1);objective=a.square()/b
    better=objective>best;code=torch.where(better[:,None],u,code);rho=torch.where(better,j,rho);best=torch.maximum(best,objective)
  with stage(rec,f'scale_{bits}bit'):
   w=code.double()-mid;ss=((w*xd).sum(1)/w.square().sum(1)).float()
  with stage(rec,f'pack_{bits}bit'):packed[start:start+len(v)]=pack(code,bits)
  with stage(rec,'code_scale_histogram_write'):scale[start:start+len(v)]=ss;hist+=torch.bincount(rho,minlength=41)
 with stage(rec,'encoder_checks_and_histogram_cpu'):
  assert bool(torch.isfinite(scale).all());hist.cpu().tolist()
 return dict(code=packed,scale=scale,bits=bits,d=d)
def encode_all(ctx,cfg,cols,rec=None,checks=True):
 n=len(ctx.mapping);reps=[]
 with stage(rec,'bias_original_cross_term'):ctx.prepare_cr()
 for w,b,col in zip(cfg['dims'],cfg['bits'],cols):
  with stage(rec,'projection_output_allocation'):raw=torch.empty((n,w),device='cuda')
  for s in range(0,n,16384):
   with stage(rec,'full_residual'):
    ids=ctx.mapping[s:s+16384];res=ctx.x[ids]-ctx.c[ctx.labels[ids]]
   with stage(rec,'fused_pca_rotation_projection'):raw[s:s+len(ids)]=res@col
  if b==16:
   with stage(rec,'fp16_head_write'):rep=raw.half()
  else:rep=profiled_encode(raw,b,rec) if rec else encode(raw,b)[0]
  reps.append(rep);del raw
 with stage(rec,'transform_assembly'):p=torch.cat(cols,1)
 orth=None
 if checks:
  with stage(rec,'aux_orthogonality_check'):
   orth=float((p.double().T@p.double()-torch.eye(ctx.d,device='cuda')).abs().max());assert orth<1e-5
 with stage(rec,'head_operand_copy'):
  h=cfg['stage1_dim'];head=torch.empty((n,h),device='cuda',dtype=torch.float16)
  for s in range(0,n,16384):head[s:s+16384]=decode(reps[0],slice(s,s+16384)).half()
 with stage(rec,'bias_center_projection'):
  cp=[ctx.c.double()@col.double() for col in cols];ch=ctx.c.double()@p[:,:h].double();bh=torch.empty(n,device='cuda',dtype=torch.float16);bt=torch.empty_like(bh)
 for s in range(0,n,8192):
  with stage(rec,'bias_compensation'):
   sl=slice(s,min(n,s+8192));ll=ctx.lenc[sl];v=ctx.cr[sl].clone()
   for j,rep in enumerate(reps):
    if isinstance(rep,torch.Tensor):v-=(cp[j][ll]*rep[sl].double()).sum(1)
    else:v-=(cp[j][ll]*coordinates(rep,sl).double()).sum(1)*rep['scale'][sl].double()
   bt[sl]=v.half();bh[sl]=(ctx.cr[sl]-(ch[ll]*head[sl].double()).sum(1)).half()
 with stage(rec,'beta_delta'):bd=(bt.float()-bh.float()).half()
 digest=None
 if checks:
  with stage(rec,'aux_transform_hash'):digest=ah(p.cpu().numpy())
 return dict(cols=cols,reps=reps,head=head,bh=bh,bt=bt,bd=bd,p=p,orthogonality=orth,pstar_sha256=digest)
def layout(ctx,cfg,rep,ds,rec=None):
 with stage(rec,'final_layout_and_initialization'):
  idx=ctx.index(cfg,rep,2 if ds=='GIST' else 0,'production_a' if ds in ['GIST','COHERE'] else 'packed')
 return idx
def build(x,c,l,ds,rec=None):
 cfg=config(ds)
 with stage(rec,'zero_mapping_sort_offsets'):ctx=Context(x,c,l)
 pca(ctx,rec);cols=parameters(ctx,cfg,rec);rep=encode_all(ctx,cfg,cols,rec,True);idx=layout(ctx,cfg,rep,ds,rec)
 return ctx,rep,idx
