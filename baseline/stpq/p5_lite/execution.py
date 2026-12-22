"""Existing deployment paths only. No calibration is called by query()."""
from .common import *
from .data import inventory
import torch,gc
from baseline.stpq.p4_mode_a import api as p4api
from baseline.stpq.p1_method_validation import api as p1api
from baseline.stpq.fixed_cuvs_partition import ours
from baseline.stpq.p4_mode_a.bench import exclusive
from baseline.stpq.p4_mode_a.evaluate import hit_counts,metrics,native,native_rmse
def clear():gc.collect();torch.cuda.empty_cache()
def move(idx,device):
 memo={};out={}
 for k,v in idx.items():
  if isinstance(v,torch.Tensor):
   if id(v) not in memo:memo[id(v)]=v.to(device)
   out[k]=memo[id(v)]
  else:out[k]=v
 return out
def path_for(ds,c):
 if ds in ['COHERE','GIST']:
  deployed=[192,192,384] if ds=='COHERE' else [160,448,352]
  if c['dims']==deployed:return 'production_a',2 if ds=='GIST' else 0,'P1'
  return 'packed',2,'P1'
 return 'packed',0,'P4'
def query(idx,q,tc,r,lk,details=False,diagnose=False):
 api=p1api if idx['p5_path']=='P1' else p4api
 return api.search(idx,q,tc,r,lk,idx['p5_mode'],details=details,diagnose=diagnose)
def build(ctx,c):
 start=sync_time();ctx.prepare_cr();rep=ctx.materialize(c);backend,mode,path=path_for(ctx.ds,c)
 idx=ctx.index(c,rep,mode,backend);idx.update(p5_path=path,p5_mode=mode)
 elapsed=sync_time()-start;assert sum(inventory(idx).values())==resident(ctx.meta,c['dims'])
 return rep,idx,elapsed
def full_index(ctx):
 idx,_=ours.build(ctx.x[ctx.mapping],ctx.c,ctx.lenc,0,True);idx.update(mapping=ctx.mapping,zeros=ctx.zeros);return idx
def full_query(idx,q,tc):
 ids,s,_=ours.search(idx,q,tc,10,10,True);return ours.merge_zero(ids,s,idx['mapping'],idx['zeros'],q)
def coverage(ctx,idx,q,gt,tc,r,lk):
 ids,_,ex=query(idx,q,tc,r,lk,details=True);ci=ex['candidates'].long()
 orig=ctx.mapping[ctx.order[ci.clamp_min(0)]];orig.masked_fill_(ci<0,-1)
 hit=hit_counts(ids.cpu().numpy(),gt);cov=hit_counts(orig.cpu().numpy(),gt)
 route=(ctx.labels[torch.as_tensor(gt[:,:10],device='cuda')][:,:,None]==ex['clusters'][:,None,:]).any(2).sum(1).cpu().numpy()
 assert (hit<=cov).all() and (cov<=route).all()
 return dict(recall=float(hit.mean()/10),coverage=float(cov.mean()/10),route_coverage=float(route.mean()/10)),dict(hits=hit,coverage=cov,route=route)
