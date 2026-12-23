from .common import *
import torch
from baseline.stpq.equal_bit_p06.codec import pack,unpack,coordinates,dot,clip_block

def quantiles(t):
 return np.quantile(t.float().cpu().numpy(),[0,.5,.9,.99,1]).tolist()
def choose(x,b,key,fp):
 dtype=torch.float32 if fp else torch.float64
 n=len(x);levels=2**b;mid=(levels-1)/2
 mx=x.abs().amax(1);xd=x.to(dtype);s=xd.square().mean(1).sqrt()
 best=torch.full_like(s,-1);idx=torch.zeros_like(mx,dtype=torch.long)
 code=torch.zeros_like(x,dtype=torch.int16);ties=torch.zeros_like(idx)
 count=torch.zeros_like(idx);diff=torch.zeros_like(idx,dtype=torch.bool)
 def attempt(j,delta,valid=True):
  nonlocal best,idx,code,ties,count,diff
  assert delta.dtype==torch.float32
  u=(x/torch.where(delta>0,delta,torch.ones_like(delta))[:,None]).floor().add(levels//2).clamp(0,levels-1).short()
  w=u.to(dtype)-mid
  obj=(w*xd).sum(1).square()/w.square().sum(1)
  assert obj.dtype==dtype
  diff|=(count>0)&(u!=code).any(1)&valid
  count+=valid
  better=((obj>best)|((obj==best)&(j<idx)))&valid
  ties=torch.where((obj>best)&valid,0,ties+((obj==best)&valid).long())
  idx=torch.where(better,j,idx);best=torch.where(better,obj,best)
  code=torch.where(better[:,None],u,code)
 if key in GRIDS:
  for j in GRIDS[key]:attempt(j,mx*(2*RHO[j]/levels))
  if key=='CF':
   coarse=idx.clone()
   for k in [-2,-1,1,2]:
    j=coarse+k;delta=torch.tensor([2*r/levels for r in RHO],device=x.device,dtype=x.dtype)[j.clamp(0,40)]
    attempt(j,mx*delta,(j>=0)&(j<=40))
 else:
  for j,a in enumerate(RMS[key]):attempt(j,(s*a).float()*(2/levels))
 w=code.to(dtype)-mid;scale=((w*xd).sum(1)/w.square().sum(1)).float()
 return code,scale,idx,ties,count,diff,mx,s

def encode(x,b,key,fp,ref=None):
 n,d=x.shape;dev=x.device
 rep=dict(code=torch.empty((n,d*b//8),device=dev,dtype=torch.uint8),scale=torch.empty(n,device=dev),d=d,bits=b)
 stats=[];objective=[];ss=torch.zeros(6,device=dev,dtype=torch.double)
 for start in range(0,n,8192):
  sl=slice(start,start+8192);v=x[sl]
  u,a,j,t,c,diff,mx,s=choose(v,b,key,fp)
  buf=pack(u,b);rep['code'][sl]=buf;rep['scale'][sl]=a
  assert torch.equal(unpack(buf,b,d),u)
  w=u.double()-(2**b-1)/2;xd=v.double()
  e=xd.square().sum(1);objective.append(((w*xd).sum(1).square()/w.square().sum(1))/torch.where(e>0,e,1))
  ss[0]+=(xd-w*a[:,None]).square().sum();ss[1]+=e.sum()
  ss[2]+=((u==0)|(u==2**b-1)).sum()
  if ref is not None:
   z=unpack(ref['code'][sl],b,d);ss[3]+=(u!=z).sum();ss[4]+=(u!=z).any(1).sum()
  ratio=mx.double()/torch.where(s>0,s.double(),1.)
  ts=ratio*torch.tensor(RHO,device=dev,dtype=torch.double)[j] if key in GRIDS else torch.tensor(RMS[key],device=dev,dtype=torch.double)[j]
  ss[5]+=(ts>ratio).sum()
  stats.append(torch.stack([j,t,c,diff,ratio,ts,s==0],1).double())
  if start==0:
   # Direct block reconstruction validates the cache key and candidate arithmetic.
   if key=='G41' and not fp:
    z,k,r=clip_block(v,b);assert torch.equal(u,z) and torch.equal(a,k) and torch.equal(j,r)
   vec=dict(input=v[0,:32].tolist(),packed=buf[0,:32*b//8].tolist(),scale=a[0].item(),winner=int(j[0]),d=d)
 j,t,c,diff,ratio,ts,zero=torch.cat(stats).T
 obj=torch.cat(objective)
 assert torch.isfinite(rep['scale']).all() and torch.isfinite(obj).all()
 loss=0 if ref is None else float((ref['obj']-obj).mean())
 rep['obj']=obj
 v=ss.tolist();hist=torch.bincount(j.long(),minlength=41 if key in GRIDS else len(RMS[key])).tolist()
 rec=dict(bits=b,key=key,select_fp32=fp,n=n,width=d,nmse=v[0]/v[1],saturation=v[2]/(n*d),changed_fraction=v[3]/(n*d),changed_rows=v[4]/n,above_max=v[5]/n,objective_loss=loss,mean_count=float(c.mean()),ties=float((t>0).double().mean()),distinct_codes=float(diff.mean()),zero_rows=int(zero.sum()),hist=hist,max_over_rms=quantiles(ratio),cut_over_rms=quantiles(ts),scale_error=quantiles((rep['scale']-ref['scale']).abs()) if ref else [0.]*5,regression=vec)
 if key=='G41':rec.update(rho=quantiles(torch.tensor(RHO,device=dev)[j.long()]),rho1=hist[40]/n)
 return rep,rec

def parts(ctx,cols,head):
 n=len(ctx.mapping);res={}
 for fp in [0,1]:
  dt=torch.float32 if fp else torch.float64
  cp=ctx.c.to(dt)@cols[0].to(dt)
  cr=torch.empty(n,dtype=dt,device='cuda')
  for s in range(0,n,16384):
   sl=slice(s,s+16384);ids=ctx.mapping[sl];c=ctx.c[ctx.lenc[sl]]
   cr[sl]=(c.to(dt)*(ctx.x[ids]-c).to(dt)).sum(1)
  for s in range(0,n,8192):
   sl=slice(s,s+8192);cr[sl]-=(cp[ctx.lenc[sl]]*head[sl].to(dt)).sum(1)
  res[fp]=cr
 return res
def cross(ctx,col,rep,fp):
 dt=torch.float32 if fp else torch.float64
 cp=ctx.c.to(dt)@col.to(dt)
 term=torch.empty(len(ctx.mapping),dtype=dt,device='cuda')
 for s in range(0,len(term),8192):
  sl=slice(s,s+8192)
  term[sl]=(cp[ctx.lenc[sl]]*coordinates(rep,sl).to(dt)).sum(1)*rep['scale'][sl].to(dt)
 return term
def bias(cr,m,f):
 bh=cr.half();bt=((cr-m)-f).half();bd=(bt.float()-bh.float()).half()
 assert all(torch.isfinite(x).all() for x in (bh,bt,bd))
 return dict(bh=bh,bt=bt,bd=bd)
