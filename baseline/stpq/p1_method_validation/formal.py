import argparse,gc,time,traceback
import torch
from .common import *
from .data import Context,inventory,gpu
from .evaluate import Scanner,metrics,hit_counts,paired_ci
from .api import search
from .bench import measure,stages,exclusive
from baseline.stpq.equal_bit_offline.common import archived
@torch.no_grad()
def run(ds):
 configure();lock();exclusive();dest=OUT/('p1_1' if ds=='LAION' else 'p1_2')/ds;dest.mkdir(parents=True,exist_ok=True)
 ctx=Context(ds);ctx.test();scanner=Scanner(ctx,ctx.q);tc,r,lk=BUDGET[ds];items={};quality=[];hits={};native=archived(ds,'rabitq_individual')
 for name,bits,dims in FORMAL[ds]:
  config=cfg(bits,dims,name);folder=dest/name;folder.mkdir(exist_ok=True);print(ds,'BUILD',name,flush=True)
  rep=ctx.materialize(config);met=metrics(ctx,rep,ctx.q,ctx.pairs);qh=(ctx.q@rep['p'][:,:config['stage1_dim']]).half()
  _,ci=scanner.scan(rep['head'],qh,rep['bh']);oi=scanner.rerank(rep,ci);oh=hit_counts(oi,ctx.gt);cov=hit_counts(ci,ctx.gt).mean()/10
  row=dict(dataset=ds,**config,**met,offline_recall=float(oh.mean()/10),offline_coverage=float(cov),build_s=rep['build_s'],pstar_sha256=rep['pstar_sha256'],orthogonality=rep['orthogonality'])
  hits[name+'_offline']=oh
  if name=='B4':
   row.update(cuda_status='NOT_APPLICABLE',reason='Locked offline-only factorial control');dump(folder/'QUALITY.json',row);quality.append(row);del rep;gc.collect();torch.cuda.empty_cache();continue
  backend='production_b' if ds=='LAION' and name=='B3' else ('production_a' if name=='A1' else 'packed')
  mode=2 if ds=='GIST' and name=='A1' else 0
  idx=ctx.index(config,rep,mode,backend);cuda=[]
  for m in ([mode] if name in ['A1','B3'] else [0,2]):
   idx['beta_aux']=(rep['bd'] if m==0 else rep['bt'])[ctx.order].contiguous();out,_,ex=search(idx,ctx.q,tc,r,lk,m,details=True)
   cc=ex['candidates'].long();cc_orig=ctx.mapping[ctx.order[cc.clamp_min(0)]];cc_orig.masked_fill_(cc<0,-1)
   ch=hit_counts(out.cpu().numpy(),ctx.gt);hcov=hit_counts(cc_orig.cpu().numpy(),ctx.gt)
   cuda.append(dict(mode=m,recall=float(ch.mean()/10),coverage=float(hcov.mean()/10),offline_difference_pp=float((ch.mean()-oh.mean())*10)))
   if m==mode:hits[name+'_cuda']=ch
   if name not in ['A1','B3'] and m==0 and abs(cuda[-1]['offline_difference_pp'])<=.02+1e-12:break
   if name not in ['A1','B3'] and m==2:mode=2;hits[name+'_cuda']=ch
  idx['beta_aux']=(rep['bd'] if mode==0 else rep['bt'])[ctx.order].contiguous();inv=inventory(idx);total=sum(inv.values());selected=next(v for v in cuda if v['mode']==mode)
  row.update(cuda_modes=cuda,selected_mode=mode,backend=backend,cuda_recall=selected['recall'],cuda_coverage=selected['coverage'],resident_bytes=total,resident_mib=total/2**20,resident_cap_mib=native['resident_mib'],neighbor_ratio=met['neighbor_rmse']/native['neighbor_rmse'],storage_inventory=inv,
   execution_pass=abs(selected['offline_difference_pp'])<=.02+1e-12,quality_pass=selected['recall']>=FP16[ds]-.002-1e-12 and met['neighbor_rmse']<=native['neighbor_rmse'] and total<=native['resident_mib']*2**20+1)
  dump(folder/'QUALITY.json',row);quality.append(row);items[name]=(idx,mode);print(ds,name,row['cuda_recall'],row['neighbor_ratio'],flush=True)
  del rep,qh,ci,oi,out,ex,cc,cc_orig;gc.collect();torch.cuda.empty_cache()
 dump(dest/'QUALITY.json',quality);np.savez_compressed(dest/'PER_QUERY_HITS.npz',**hits)
 dump(dest/'PAIRED_BOOTSTRAP.json',{f'{a}_vs_{b}':paired_ci(hits[a],hits[b]) for a in hits for b in hits if a>b and a.endswith('cuda') and b.endswith('cuda')})
 main=measure(items,ctx.q,ctx.gt,tc,r,lk,dest/'main');breakdown={n:stages(i,ctx.q,tc,r,lk,m) for n,(i,m) in items.items()};dump(dest/'STAGE_BREAKDOWN.json',breakdown)
 rows=list(main)
 if ds!='LAION':
  for rr in RGRID[ds]:
   for tt in TCS:
    if tt*lk<rr or (tt==tc and rr==r):continue
    rows+=measure(items,ctx.q,ctx.gt,tt,rr,lk,dest/'curves'/f'tc{tt}_r{rr}')
    write_csv(dest/'BENCH_RESULTS.csv',rows);print(ds,'TIMED',tt,rr,flush=True)
 write_csv(dest/'BENCH_RESULTS.csv',rows);dump(dest/'COMPLETE.json',dict(status='PASS',configs=len(quality),points=len(rows),finished=time.time(),gpu_uuid=exclusive()))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('dataset');a=p.parse_args()
 try:run(a.dataset)
 except Exception:
  traceback.print_exc();raise
