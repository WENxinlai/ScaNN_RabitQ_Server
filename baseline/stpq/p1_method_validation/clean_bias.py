"""Supplementary stage-isolated bias checks; original factorial is retained."""
import gc,time
import torch
from .common import *
from .data import Context
from .evaluate import Scanner,hit_counts,paired_ci
@torch.no_grad()
def run():
 configure();lock();ctx=Context('LAION');ctx.test();scanner=Scanner(ctx,ctx.q);dest=OUT/'p1_4';fixed=np.load(CACHE/'attribution/FIXED_C3_CANDIDATES.npz')['ids'];rows=[];hits={}
 for bits,rot in [([10,8,7],True),([8,8,8],True),([10,8,7],False),([8,8,8],False)]:
  c=cfg(bits,[128,128,256]);rep=ctx.materialize(c,rot);qh=(ctx.q@rep['p'][:,:256]).half()
  for stage1_beta in [True,False]:
   _,ci=scanner.scan(rep['head'],qh,rep['bh'] if stage1_beta else None)
   for final_beta in [True,False]:
    name=f'{c["shape_id"]}_rot{int(rot)}_s1{int(stage1_beta)}_final{int(final_beta)}';out=scanner.rerank(rep,ci,final_beta,final_beta);fixedout=scanner.rerank(rep,fixed,final_beta,final_beta);h=hit_counts(out,ctx.gt);fh=hit_counts(fixedout,ctx.gt);hits[name]=h;hits[name+'_fixed']=fh
    rows.append(dict(config_id=name,bits=bits,rotation=rot,stage1_beta=stage1_beta,final_beta=final_beta,coverage=float(hit_counts(ci,ctx.gt).mean()/10),recall=float(h.mean()/10),fixed_recall=float(fh.mean()/10),final_formula='full_score + FP16(beta_head) + FP16(beta_delta)' if final_beta else 'full_score',stage1_formula='head_score + beta_head' if stage1_beta else 'head_score'))
  del rep,qh,ci;gc.collect();torch.cuda.empty_cache()
 write_csv(dest/'STAGE_ISOLATED_BIAS.csv',rows);dump(dest/'STAGE_ISOLATED_BIAS.json',rows);np.savez_compressed(dest/'STAGE_ISOLATED_HITS.npz',**hits);base='128b10_128b8_256b7_rot1_s11_final1';dump(dest/'STAGE_ISOLATED_CI.json',{k:paired_ci(v,hits[base]) for k,v in hits.items()});dump(dest/'COMPLETE_CLEAN_BIAS.json',dict(status='PASS',points=len(rows),time=time.time()))
if __name__=='__main__':run()
