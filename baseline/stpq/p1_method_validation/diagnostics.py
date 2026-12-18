"""Controlled Stage-1 predecoded-input counterfactual (not a deployable index)."""
import gc,time
import torch
from .common import *
from .data import Context
from .api import extension
from .bench import exclusive
from baseline.query_kernels.routing import prepare
from baseline.stpq.fixed_cuvs_partition.ours import route
@torch.no_grad()
def run(ds):
 configure();lock();exclusive();ctx=Context(ds);ctx.test();tc,r,lk=BUDGET[ds];rows=[]
 for name,bits,dims in FORMAL[ds]:
  if bits[0]==16 or name=='B4':continue
  c=cfg(bits,dims,name);rep=ctx.materialize(c);idx=ctx.index(c,rep);qh=(ctx.q@idx['p'])[:,:idx['dh']].half().contiguous();cl,vals=route(ctx.c,ctx.c.square().sum(1),ctx.q,tc);qi,ra,ptr,_,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(ctx.c));ex=torch.empty(0,device='cuda',dtype=torch.int32);head=rep['head'][ctx.order].contiguous()
  def packed():return extension('packed').stage1(idx['code0'],idx['mid'],idx['scale0'],idx['scale_mid'],qh,idx['offsets'],qi,ra,ptr,cs,idx['beta_head'],tc,lk,True,idx['d0'],idx['b0'],idx['b1'],ex)
  def decoded():return extension('fp16').stage1(head,qh,idx['offsets'],qi,ra,ptr,cs,idx['beta_head'],tc,lk,True,ex)
  a,ai=packed();b,bi=decoded();mask=(ai==bi)&(ai>=0);err=float((a[mask]-b[mask]).abs().max());assert err<1e-4
  samples={'packed':[],'predecoded':[]}
  for rnd in range(10):
   for label,fn in ([('packed',packed),('predecoded',decoded)] if rnd%2==0 else [('predecoded',decoded),('packed',packed)]):
    exclusive()
    for _ in range(2):fn()
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
    for _ in range(3):fn()
    end.record();end.synchronize();samples[label].append(start.elapsed_time(end)/3)
  rows.append(dict(config_id=name,bits=bits,dims=dims,packed_median_ms=float(np.median(samples['packed'])),predecoded_median_ms=float(np.median(samples['predecoded'])),samples=samples,matching_local_id_fraction=float((ai==bi).float().mean()),matching_score_max_error=err,extra_predecoded_bytes=head.numel()*2,interpretation='Stage-1 counterfactual changes HBM representation and decoding together; difference is not pure additive unpack instruction cost. Not deployable at equal storage.'))
  del rep,idx,head,a,b,ai,bi;gc.collect();torch.cuda.empty_cache()
 dump(OUT/'diagnostics'/ds/'UNPACK_COUNTERFACTUAL.json',rows)
if __name__=='__main__':
 import sys;run(sys.argv[1])
