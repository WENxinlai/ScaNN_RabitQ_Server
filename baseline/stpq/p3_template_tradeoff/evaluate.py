"""Frozen offline scorer, paired statistics and exact process storage audit."""
import torch, numpy as np
from .common import *
from .data import gpu
from baseline.stpq.equal_bit_offline.evaluate import topk
from baseline.stpq.equal_bit_p06.codec import decode,dot
from baseline.stpq.fixed_cuvs_partition.ours import route

class Scanner:
 def __init__(self,ctx,q,exclude=None):
  self.ctx=ctx;self.q=q;self.exclude=exclude;self.tc,self.r,self.lk=BUDGET[ctx.ds]
  cl,_=route(ctx.c,ctx.c.square().sum(1),q,self.tc);self.clusters=cl.cpu().numpy();self.cs=q@ctx.c.T
  self.ranks=np.full((len(ctx.c),len(q)),-1,np.int16)
  for j in range(self.tc):self.ranks[self.clusters[:,j],np.arange(len(q))]=j
  self.order=ctx.order.cpu().numpy();self.offset=ctx.offsets.cpu().numpy()
 @torch.no_grad()
 def scan(self,head,qh,bh=None,full=False,k=None,r=None):
  ctx=self.ctx;k=k or self.lk;r=r or self.r;nq=len(qh)
  ss=np.full((nq,self.tc,k),-np.inf,np.float32);ii=np.full((nq,self.tc,k),-1,np.int32)
  for cid in range(len(ctx.c)):
   qis=np.flatnonzero(self.ranks[cid]>=0);xis=self.order[self.offset[cid]:self.offset[cid+1]]
   if not len(qis) or not len(xis):continue
   for start in range(0,len(qis),256):
    qi=qis[start:start+256];qt=gpu(qi).long();bs=torch.empty((len(qi),0),device='cuda');bi=torch.empty_like(bs,dtype=torch.long)
    for xs in range(0,len(xis),2048):
     physical=gpu(xis[xs:xs+2048]).long();score=qh[qt].float()@head[physical].float().T
     if not full:score+=self.cs[qt,cid,None]
     if bh is not None:score+=bh[physical].float()[None]
     ids=ctx.mapping[physical].expand(len(qi),-1)
     if self.exclude is not None:score.masked_fill_(ids==self.exclude[qt,None],-torch.inf)
     bs,bi=topk(torch.cat((bs,score),1),torch.cat((bi,ids),1),k)
    ss[qi,self.ranks[cid,qi]]=bs.cpu().numpy();ii[qi,self.ranks[cid,qi]]=bi.cpu().numpy()
  outs=[];vals=[]
  for st in range(0,nq,128):
   v,i=topk(gpu(ss[st:st+128]).flatten(1),gpu(ii[st:st+128]).long().flatten(1),r);outs.append(i.cpu().numpy());vals.append(v.cpu().numpy())
  return np.concatenate(vals),np.concatenate(outs)
 def finish(self,score,ids,st):
  ctx=self.ctx
  if len(ctx.zeros):score=torch.cat((score,torch.zeros((len(ids),len(ctx.zeros)),device='cuda')),1);ids=torch.cat((ids,ctx.zeros[None].expand(len(ids),-1)),1)
  _,out=topk(score,ids,10);out=out.cpu().numpy();zero=(self.q[st:st+len(out)].square().sum(1)==0).cpu().numpy();out[zero]=np.arange(10)
  return out
 @torch.no_grad()
 def rerank(self,rep,ids,bh=True,bd=True,direct=False):
  ctx=self.ctx;qr=[self.q@c for c in rep['cols']];outputs=[]
  for st in range(0,len(self.q),32):
   ii=gpu(ids[st:st+32]).long();safe=ii.clamp_min(0);rows=ctx.inverse[safe].clamp_min(0);nq,r=ii.shape
   score=(self.q[st:st+nq,None,:]*ctx.c[ctx.labels[safe]]).sum(2)
   for queries,part in zip(qr,rep['reps']):
    if part is None:continue
    qq=queries[st:st+nq,None,:].expand(-1,r,-1).reshape(nq*r,-1);row=rows.flatten()
    score+=((qq*part[row].float()).sum(1) if isinstance(part,torch.Tensor) else dot(qq,part,row)).reshape(nq,r)
   if direct:score+=rep['bt'][rows].float()
   else:
    if bh:score+=rep['bh'][rows].float()
    if bd:score+=rep['bd'][rows].float()
   outputs.append(self.finish(score.masked_fill(ii<0,-torch.inf),ii,st))
  return np.concatenate(outputs)
 def reference(self):
  s,i=self.scan(self.ctx.x[self.ctx.mapping].half(),self.q.half(),full=True,k=10,r=10)
  return self.finish(gpu(s),gpu(i).long(),0)

def hit_counts(ids,gt):return (ids[:,:,None]==gt[:,None,:10]).any(1).sum(1)
def paired_ci(a,b,reps=2000):
 rng=np.random.default_rng(100);a=np.asarray(a)-np.asarray(b);v=[]
 for _ in range(reps):v.append(a[rng.integers(0,len(a),len(a))].mean())
 return dict(mean=float(a.mean()),ci95=np.quantile(v,[.025,.975]).tolist(),unit='hits_per_query')
@torch.no_grad()
def metrics(ctx,rep,q,pairs,bh=True,bd=True):
 ids=gpu(ctx.eval_ids).long();rr=(ctx.x[ctx.mapping[ids]]-ctx.c[ctx.lenc[ids]]).double();hat=torch.zeros_like(rr)
 for col,part in zip(rep['cols'],rep['reps']):
  if part is not None:hat+=decode(part,ids).double()@col.double().T
 nmse=float((rr-hat).square().sum()/rr.square().sum());del rr,hat
 qr=[q@col for col in rep['cols']];qh=(q@rep['p'][:,:rep['head'].shape[1]]).half();result=dict(residual_nmse=nmse)
 for kind in ('neighbor','random'):
  if kind=='neighbor':dbs=pairs['gt'].reshape(-1);qis=np.arange(len(dbs))//pairs['gt'].shape[1]
  else:dbs=pairs['random_db'];qis=pairs['random_query']
  ss=hs=0.
  for st in range(0,len(dbs),2048):
   db=gpu(dbs[st:st+2048]).long();qi=gpu(qis[st:st+2048]).long();row=ctx.inverse[db];valid=row>=0;row=row.clamp_min(0)
   exact=(q[qi]*ctx.x[db]).sum(1);score=(q[qi]*ctx.c[ctx.labels[db]]).sum(1);head=score+(qh[qi].float()*rep['head'][row].float()).sum(1)
   for qq,part in zip(qr,rep['reps']):
    if part is None:continue
    score+=(qq[qi]*part[row].float()).sum(1) if isinstance(part,torch.Tensor) else dot(qq[qi],part,row)
   if bh:score+=rep['bh'][row].float();head+=rep['bh'][row].float()
   if bd:score+=rep['bd'][row].float()
   score=torch.where(valid,score,0);head=torch.where(valid,head,0)
   ss+=float((score.double()-exact.double()).square().sum());hs+=float((head.double()-exact.double()).square().sum())
  result[kind+'_rmse']=(ss/len(dbs))**.5;result[kind+'_head_rmse']=(hs/len(dbs))**.5
 return result
@torch.no_grad()
def native(ctx):
 from baseline.stpq.fixed_cuvs_partition.native import Native
 from baseline.stpq.pure_quant_comparison.codec import Estimator
 obj=Native(ctx.x[ctx.mapping],len(ctx.c),False,ctx.c,ctx.lenc.to(torch.uint32));inv=obj.inventory()
 cap=sum(r['bytes'] for r in inv if r['kind']=='index')+ctx.mapping.numel()*8+ctx.zeros.numel()*8
 rot=next(z for z in inv if z['name']=='rotation');stored_d=int(round((rot['bytes']/4)**.5))
 assert stored_d>=ctx.d and stored_d*stored_d*4==rot['bytes']
 cc=torch.nn.functional.pad(ctx.c,(0,stored_d-ctx.d)) if stored_d!=ctx.d else ctx.c
 est=Estimator(obj,ctx.mapping,ctx.zeros,cc,ctx.labels,ctx.n,stored_d,'rabitq_individual');obj.close();ctx.meta['cap_bytes']=cap
 if stored_d!=ctx.d:
  class PaddedEstimator:
   def __init__(self,inner,width):self.inner=inner;self.width=width
   def score(self,q,db):return self.inner.score(torch.nn.functional.pad(q,(0,self.width-q.shape[1])),db)
  est=PaddedEstimator(est,stored_d)
 return est,cap,inv
@torch.no_grad()
def native_rmse(ctx,est,q,gt):
 sse=0.;dbs=gt.reshape(-1);k=gt.shape[1]
 for st in range(0,len(dbs),2048):
  db=gpu(dbs[st:st+2048]).long();qi=gpu(np.arange(st,st+len(db))//k).long();p,_=est.score(q[qi],db);exact=(q[qi]*ctx.x[db]).sum(1);sse+=float((p.double()-exact.double()).square().sum())
 return (sse/len(dbs))**.5
