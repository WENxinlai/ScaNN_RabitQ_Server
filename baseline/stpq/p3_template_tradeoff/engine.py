"""Shared P2 measurements. Frozen representations; no original-base reranking."""
import gc,time
import torch
from .common import *
from .data import Context,gpu,inventory
from .evaluate import Scanner,metrics,native,native_rmse,hit_counts
from .api import search
from .bench import exclusive
from baseline.stpq.fixed_cuvs_partition import ours

@torch.no_grad()
def full_index(ctx):
 t=sync_time();idx,_=ours.build(ctx.x[ctx.mapping],ctx.c,ctx.lenc,0,True)
 idx.update(mapping=ctx.mapping,zeros=ctx.zeros)
 return idx,sync_time()-t

def full_search(idx,q,tc):
 ids,scores,_=ours.search(idx,q,tc,10,10,True)
 return ours.merge_zero(ids,scores,idx['mapping'],idx['zeros'],q)

def backend(ctx,c):
 if ctx.ds in FROZEN and c['bits']==FROZEN[ctx.ds][0] and c['dims']==FROZEN[ctx.ds][1]:
  return ('production_a' if c['bits'][0]==16 else 'production_b'),(2 if ctx.ds=='GIST' else 0)
 return 'packed',2

@torch.no_grad()
def build(ctx,c):
 t=sync_time();rep=ctx.materialize(c);be,mode=backend(ctx,c);idx=ctx.index(c,rep,mode,be)
 return rep,idx,mode,sync_time()-t

@torch.no_grad()
def cuda_quality(ctx,c,rep,idx,mode,q,gt,tc,r,lk,exclude=None):
 out,_,ex=search(idx,q,tc,r,lk,mode,details=True,exclude=exclude)
 ci=ex['candidates'].long();orig=ctx.mapping[ctx.order[ci.clamp_min(0)]];orig.masked_fill_(ci<0,-1)
 hh=hit_counts(out.cpu().numpy(),gt);cov=hit_counts(orig.cpu().numpy(),gt)
 labels=ctx.labels[gpu(gt[:,:10]).long()];cl=ex['clusters'];route=(labels[:,:,None]==cl[:,None,:]).any(2).sum(1).cpu().numpy()
 assert np.all(hh<=cov) and np.all(cov<=route)
 return dict(recall=float(hh.mean()/10),coverage=float(cov.mean()/10),route_coverage=float(route.mean()/10)),dict(hits=hh,coverage=cov,route=route)

@torch.no_grad()
def interleave(callables,q,gt,path):
 path=Path(path);path.mkdir(parents=True,exist_ok=True);rp=path/'RAW.json';raw=read(rp) if rp.exists() else []
 done={(x['round'],x['direction'],x['name']) for x in raw};names=list(callables)
 for rnd in range(5):
  for direction,order in [('forward',names),('reverse',names[::-1])]:
   for name in order:
    if (rnd,direction,name) in done:continue
    exclusive();fn=callables[name]
    for _ in range(2):fn(q)
    t=sync_time()
    for _ in range(3):ids=fn(q)
    seconds=(sync_time()-t)/3
    rec=None if gt is None else float(hit_counts(ids.cpu().numpy(),gt).mean()/10)
    raw.append(dict(name=name,round=rnd,direction=direction,seconds=seconds,recall=rec,gpu_uuid=exclusive(),timestamp=time.time()));dump(rp,raw)
 rows=[]
 for name in names:
  v=[x['seconds'] for x in raw if x['name']==name]
  assert len(v)==10 and np.isfinite(v).all() and min(v)>0
  rows.append(dict(name=name,seconds=float(np.median(v)),qps=len(q)/float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75)),recall=next(x['recall'] for x in raw if x['name']==name)))
 write_csv(path/'SUMMARY.csv',rows);return rows

def clear():gc.collect();torch.cuda.empty_cache()

def gates(row,fp16,cap,nrmse,target=None):
 return dict(quality_pass=bool(nrmse is not None and row['recall']>=fp16-.002-1e-12 and row['neighbor_rmse']<=nrmse and row['resident_bytes']<=cap and row['average_bits']<=8),
  fp16_recall=fp16,loss_pp=(fp16-row['recall'])*100,neighbor_ratio=None if nrmse is None else row['neighbor_rmse']/nrmse,
  absolute_target_pass=None if target is None else row['recall']>=target,absolute_target=target)
