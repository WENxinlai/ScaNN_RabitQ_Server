"""New paired budget grid; old P1 curves remain immutable historical sources."""
from .engine import *
from .bench import stages

def configs(ds):
 grid=lock()['grids'][ds]
 if ds=='LAION':return [cfg([10,8,7],d,'B3' if i==0 else 'N'+str(i)) for i,d in enumerate(grid['dims'])]
 if ds in ['COHERE','GIST']:return [cfg(b,d,n) for n,b,d in FORMAL[ds] if n in grid['configs']]
 if ds=='DEEP':return [cfg(b,d) for b,d in grid['configs']]+[cfg([8],[96])]
 root=OUT/'p2_1'/ds;selections=read(root/'SELECTION_LOCK.json');pool={c['shape_id']:c for c in read(root/'CANDIDATE_LOCK.json')['oracle']}
 ids={x['selected'] for x in selections['selections'] if x['selected'] and x['seed']==100 and x['method']=='A4_Hybrid' and x['rule']=='bonferroni'};ids.add('256b16_768b8_512b4')
 return [pool[k] for k in sorted(ids) if k in pool]

@torch.no_grad()
def run(ds):
 configure();lock();exclusive();dest=OUT/('p2_4' if ds in ['DEEP','OPENAI'] else 'p2_2')/ds;dest.mkdir(parents=True,exist_ok=True)
 ctx=Context(ds);ctx.test();est,cap,inv=native(ctx);nr=native_rmse(ctx,est,ctx.q,ctx.pairs['gt']);del est;clear()
 fp,fptime=full_index(ctx);items={};quality={};perquery={}
 for c in configs(ds):
  print('BUILD',ds,c['shape_id'],flush=True);rep,idx,mode,build_s=build(ctx,c);met=metrics(ctx,rep,ctx.q,ctx.pairs)
  row=dict(**c,**met,resident_bytes=sum(inventory(idx).values()),resident_inventory=inventory(idx),average_bits=sum(b*d for b,d in zip(c['bits'],c['dims']))/ctx.d,build_s=build_s,mode=mode)
  items[c['config_id']]=(idx,mode,c);quality[c['config_id']]=row;del rep;clear()
 dump(dest/'REPRESENTATIONS.json',quality);grid=lock()['grids'][ds];lk=grid.get('local_k',BUDGET[ds][2]);rows=[]
 absolute_reference=FP16[ds] if ds in FP16 else read(ROOT/'V100/stpq/p1_method_validation/p1_3'/ds/'FORMAL_REFERENCE.json')['fp16_recall']
 for tc in grid['tc']:
  for r in grid['R']:
   if tc*lk<r:continue
   fn={name:(lambda q,idx=idx,mode=mode:search(idx,q,tc,r,lk,mode)[0]) for name,(idx,mode,c) in items.items()}
   measured=interleave(fn,ctx.q,ctx.gt,dest/f'tc{tc}_r{r}')
   refids=full_search(fp,ctx.q,tc);refhits=hit_counts(refids.cpu().numpy(),ctx.gt);ref=float(refhits.mean()/10);perquery[f'fp16_tc{tc}']=refhits
   for m in measured:
    name=m['name'];idx,mode,c=items[name];qu,hits=cuda_quality(ctx,c,None,idx,mode,ctx.q,ctx.gt,tc,r,lk)
    row={**quality[name],**m,**qu,'dataset':ds,'top_c':tc,'R':r,'local_k':lk};row.update(gates(row,ref,cap,nr,absolute_reference-.002));rows.append(row)
    perquery[f'{name}_tc{tc}_r{r}']=hits['hits']
   write_csv(dest/'RESULTS.csv',rows);dump(dest/'RESULTS.json',rows);np.savez_compressed(dest/'PER_QUERY_HITS.npz',**perquery);print('TIMED',ds,tc,r,flush=True)
 tc,r,lk=BUDGET[ds];dump(dest/'STAGES.json',{name:stages(idx,ctx.q,tc,r,lk,mode) for name,(idx,mode,c) in items.items()})
 dump(dest/'COMPLETE.json',dict(status='PASS',points=len(rows),gpu_uuid=exclusive(),native_rmse=nr,cap_bytes=cap,finished=time.time()))
