"""Audit block-boundary ties in diagnostic (not selector) global pseudo GT."""
from .common import *
from .data import Context,gpu
from baseline.stpq.equal_bit_offline.evaluate import topk
from baseline.stpq.fixed_cuvs_partition.ours import route
import torch
@torch.no_grad()
def main():
 configure();results=[]
 for ds in DATASETS:
  ctx=Context(ds,selector=True);dest=OUT/ds/'diagnostics'
  with np.load(dest/'PSEUDO_GLOBAL_GT.npz') as z:sample=z['ids'];old=z['gt']
  ex=gpu(sample).long();q=ctx.x[ex];full=[];ties=0;t=sync_time()
  for st in range(0,len(q),64):
   qq=q[st:st+64];bs=torch.full((len(qq),10),-torch.inf,device='cuda');bi=torch.full((len(qq),10),-1,device='cuda',dtype=torch.long)
   for j in range(0,ctx.n,32768):
    s=qq@ctx.x[j:j+32768].T;ids=torch.arange(j,j+s.shape[1],device='cuda').expand(len(qq),-1);s.masked_fill_(ids==ex[st:st+len(qq),None],-torch.inf)
    v=s.topk(11,dim=1).values;ties+=int((v[:,9]==v[:,10]).sum())
    ss,ii=topk(s,ids,10);bs,bi=topk(torch.cat((bs,ss),1),torch.cat((bi,ii),1),10)
   full.append(bi.cpu().numpy())
  full=np.concatenate(full);eq=np.array_equal(full,old)
  result=dict(dataset=ds,old_gt_hash=ah(old),strict_gt_hash=ah(full),identical_ids=eq,different_queries=int((full!=old).any(1).sum()),local_top10_boundary_ties=ties,wall_s=sync_time()-t,formal_query_reads=0,selector_unchanged=True)
  if not eq:
   np.savez_compressed(dest/'PSEUDO_GLOBAL_GT_TIE_SAFE.npz',ids=sample,gt=full)
   with np.load(OUT/ds/'selection/MAIN_CANDIDATES.npz') as z:candidate=z['candidates'];probe=z['probe_gt']
   cl,_=route(ctx.c,ctx.c.square().sum(1),q,64);routed=(ctx.labels[gpu(full).long()][:,:,None]==cl[:,None,:]).any(2).cpu().numpy();route_hits=routed.sum(1);rows=[]
   for k in range(len(candidate)):
    hit=(candidate[k,:,:,None]==full[:,None,:]).any(1)
    rows.append(dict(h=(k+1)*32,global_route_coverage=float(route_hits.mean()/10),global_candidate_coverage=float(hit.sum(1).mean()/10),routed_global_gt_survival=float((hit&routed).sum()/route_hits.sum())))
   csv_write(dest/'GLOBAL_GT_DIAGNOSTIC_TIE_SAFE.csv',rows)
  dump(dest/'STRICT_GT_AUDIT.json',result);results.append(result);print(ds,result,flush=True);del ctx;torch.cuda.empty_cache()
 dump(OUT/'STRICT_GT_AUDIT.json',results)
if __name__=='__main__':main()
