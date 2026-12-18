import gc,itertools,time
import torch
from .common import *
from .data import Context
from .evaluate import Scanner,metrics,hit_counts,paired_ci
@torch.no_grad()
def run():
 configure();lock();dest=OUT/'p1_4';dest.mkdir(parents=True,exist_ok=True);ctx=Context('LAION');ctx.test();scanner=Scanner(ctx,ctx.q);rows=[];hits={};fixed=None
 # C3 first, so every subsequent point can replay exactly its candidate IDs.
 for bits,rot in [([10,8,7],True),([8,8,8],True),([10,8,7],False),([8,8,8],False)]:
  config=cfg(bits,[128,128,256]);rep=ctx.materialize(config,rot);qh=(ctx.q@rep['p'][:,:256]).half()
  for bh in [True,False]:
   _,ci=scanner.scan(rep['head'],qh,rep['bh'] if bh else None)
   if fixed is None:fixed=ci.copy();(CACHE/'attribution').mkdir(parents=True,exist_ok=True);np.savez_compressed(CACHE/'attribution/FIXED_C3_CANDIDATES.npz',ids=fixed)
   for bd in [True,False]:
    key=f'{config["shape_id"]}_rot{int(rot)}_bh{int(bh)}_bd{int(bd)}';met=metrics(ctx,rep,ctx.q,ctx.pairs,bh,bd)
    out=scanner.rerank(rep,ci,bh,bd);replay=scanner.rerank(rep,fixed,bh,bd);h=hit_counts(out,ctx.gt);rh=hit_counts(replay,ctx.gt);hits[key]=h;hits[key+'_replay']=rh
    row=dict(config_id=key,bits=bits,dims=config['dims'],rotation=rot,beta_head=bh,beta_delta=bd,**met,coverage=float(hit_counts(ci,ctx.gt).mean()/10),recall=float(h.mean()/10),fixed_replay_recall=float(rh.mean()/10),candidate_sha256=ah(ci),fixed_candidate_sha256=ah(fixed),pstar_sha256=rep['pstar_sha256'])
    rows.append(row);dump(dest/(key+'.json'),row);write_csv(dest/'RESULTS.csv',rows);print('ATTRIBUTION',key,row['recall'],flush=True)
  del rep,qh,ci;gc.collect();torch.cuda.empty_cache()
 np.savez_compressed(dest/'PER_QUERY_HITS.npz',**hits);base='128b10_128b8_256b7_rot1_bh1_bd1'
 dump(dest/'PAIRED_BOOTSTRAP.json',{k:paired_ci(v,hits[base]) for k,v in hits.items()})
 dump(dest/'COMPLETE.json',dict(status='PASS',points=len(rows),finished=time.time()))
if __name__=='__main__':run()
