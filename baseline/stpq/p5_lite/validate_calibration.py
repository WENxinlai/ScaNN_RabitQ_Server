"""Independent verification costs; results never feed the selector."""
from .common import *
from .data import Context,gpu
from .calibrate import scan,merge
from baseline.stpq.p4_mode_a.api import extension as reference
from baseline.stpq.p3_template_tradeoff.data import exact_gt
from baseline.stpq.fixed_cuvs_partition.ours import route
from baseline.query_kernels.routing import prepare
import argparse,torch
@torch.no_grad()
def main():
 a=argparse.ArgumentParser();a.add_argument('--dataset',required=True);args=a.parse_args();configure();ds=args.dataset
 ctx=Context(ds);dest=OUT/ds/'diagnostics';dest.mkdir(parents=True,exist_ok=True)
 mainpath=OUT/ds/'selection/SELECTION_LOCK.json';main=read(mainpath);assert sha(mainpath)==(mainpath.with_suffix('.sha256')).read_text().strip()
 with np.load(OUT/ds/'selection/MAIN_CANDIDATES.npz') as z:sample=z['sample_ids'];gt=z['probe_gt'];candidate=z['candidates']
 ids=gpu(sample).long();q=ctx.x[ids];cl,vals=route(ctx.c,ctx.c.square().sum(1),q,64);qi,ra,ptr,_,cs=prepare(cl.int(),vals,len(ctx.c));ex=ctx.sorted_inverse[ctx.inverse[ids]].int()
 ctx.prepare_cr();rows=[];start=sync_time()
 for j,h in enumerate(range(32,min(256,ctx.d-64)+1,32)):
  t=sync_time();head=torch.empty((len(ctx.mapping),h),device='cuda',dtype=torch.float16);bh=torch.empty(len(ctx.mapping),device='cuda',dtype=torch.float16);cp=ctx.c.double()@ctx.p[:,:h].double()
  for st in range(0,len(ctx.mapping),16384):
   b=ctx.mapping[st:st+16384];hd=((ctx.x[b]-ctx.c[ctx.labels[b]])@ctx.p[:,:h]).half();head[st:st+len(b)]=hd
   bh[st:st+len(b)]=(ctx.cr[st:st+len(b)]-(cp[ctx.labels[b]]*hd.double()).sum(1)).half()
  hs=head[ctx.order].contiguous();bs=bh[ctx.order].contiguous();qh=(q@ctx.p)[:,:h].half().contiguous()
  ss,rr=reference('fp16').stage1(hs,qh,ctx.offsets,qi,ra,ptr,cs,bs,64,LK[ds],True,ex)
  ii,_=merge(ss,rr,ctx.originals,128);out=ii.cpu().numpy()
  overlap=(out[:,:,None]==candidate[j,:,None,:]).any(2).mean(1)
  prod_hits=(out[:,:,None]==gt[:,None,:]).any(1).sum(1);shared_hits=(candidate[j,:,:,None]==gt[:,None,:]).any(1).sum(1)
  diff=(prod_hits.mean()-shared_hits.mean())/10*100
  rows.append(dict(h=h,production_coverage=float(prod_hits.mean()/10),shared_coverage=float(shared_hits.mean()/10),coverage_difference_pp=float(diff),candidate_overlap_mean=float(overlap.mean()),candidate_overlap_min=float(overlap.min()),pass_005pp=bool(abs(diff)<=.05+1e-12),validation_seconds=sync_time()-t))
  del head,bh,hs,bs
 csv_write(dest/'PREFIX_VS_PRODUCTION.csv',rows)
 t=sync_time();full=exact_gt(ctx,q,exclude=ids,k=10);gt_s=sync_time()-t
 labels=ctx.labels[gpu(full).long()];routed=(labels[:,:,None]==cl[:,None,:]).any(2).cpu().numpy();route_hits=routed.sum(1)
 diag=[]
 for j,h in enumerate(range(32,min(256,ctx.d-64)+1,32)):
  hit=(candidate[j,:,:,None]==full[:,None,:]).any(1);survive=(hit&routed).sum()
  diag.append(dict(h=h,probe_coverage=main['main']['coverage'][str(h)],global_route_coverage=float(route_hits.mean()/10),global_candidate_coverage=float(hit.sum(1).mean()/10),routed_global_gt_survival=float(survive/route_hits.sum()),full_gt_seconds=gt_s))
 csv_write(dest/'GLOBAL_GT_DIAGNOSTIC.csv',diag);np.savez_compressed(dest/'PSEUDO_GLOBAL_GT.npz',ids=sample,gt=full,route_hits=route_hits)
 sensitivity=[]
 for n,seed,tc,r in [(128,100,64,128),(512,100,64,128),(256,42,64,128),(256,2026,64,128),(256,100,32,64),(256,100,96,256)]:
  path=dest/f'sensitivity_n{n}_s{seed}_tc{tc}_r{r}.json'
  result=read(path) if path.exists() else scan(ctx,n,seed,tc,r)
  if not path.exists():dump(path,result)
  for cap in [100,120]:
   decision=decide(ctx.meta,result['coverage'],ctx.meta['cap_bytes']*cap//100)
   sensitivity.append(dict(n=n,seed=seed,top_c=tc,R=r,gamma=.990,cap=cap,status=decision['status'],dims=None if decision['selected'] is None else decision['selected']['dims'],total_s=result['total_s']))
 for cap in [100,120]:
  good=[(h,allocation(ctx.meta,int(h),ctx.meta['cap_bytes']*cap//100)) for h,v in main['main']['coverage'].items() if v>=.995]
  good=[(int(h),c) for h,c in good if c is not None];good.sort()
  sensitivity.append(dict(n=256,seed=100,top_c=64,R=128,gamma=.995,cap=cap,status='SELECTED' if good else 'REJECT',dims=good[0][1]['dims'] if good else None,total_s=main['main']['total_s'],reuse_main_scan=True))
 csv_write(dest/'SENSITIVITY.csv',sensitivity)
 dump(dest/'COMPLETE.json',dict(status='PASS' if all(r['pass_005pp'] for r in rows) else 'FAIL',formal_query_reads=0,formal_gt_reads=0,full_pseudo_gt_only=True,total_s=sync_time()-start,max_abs_coverage_difference_pp=max(abs(r['coverage_difference_pp']) for r in rows)))
 print('DIAGNOSTICS DONE',ds,flush=True)
if __name__=='__main__':main()
