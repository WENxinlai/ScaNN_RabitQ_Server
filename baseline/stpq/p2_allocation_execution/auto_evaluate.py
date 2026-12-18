"""Independent test worker after spherical A4 selection lock."""
from .auto_calibrate import setup

def run(ds):
 parent,part,sub=setup(ds)
 if (sub/'UNSUPPORTED.json').exists():return
 from .engine import Context,read,dump,cfg,FROZEN,build,metrics,cuda_quality,full_index,full_search,hit_counts,gates,inventory,native,native_rmse,interleave,clear,BUDGET,FP16
 from .common import sha
 import torch,time
 dest=sub/'p2_1'/ds;sel=read(dest/'SELECTION_LOCK.json');chosen=next(s for s in sel['selections'] if s['method']=='A4_Hybrid' and s['rule']=='bonferroni')['selected']
 candidates={c['shape_id']:c for c in read(dest/'CANDIDATE_LOCK.json')['candidates']} if 'candidates' in read(dest/'CANDIDATE_LOCK.json') else {c['shape_id']:c for c in read(dest/'CANDIDATE_LOCK.json')['shortlist']}
 ctx=Context(ds);ctx.test();est,cap,_=native(ctx);nr=native_rmse(ctx,est,ctx.q,ctx.pairs['gt']);del est;clear();fp,_=full_index(ctx);tc,r,lk=BUDGET[ds];ref=float(hit_counts(full_search(fp,ctx.q,tc).cpu().numpy(),ctx.gt).mean()/10)
 configs={'frozen':cfg(*FROZEN[ds])}
 if chosen:configs['A4_Hybrid']=candidates[chosen]
 items={};rows=[]
 with torch.no_grad():
  for name,c in configs.items():
   rep,idx,mode,sec=build(ctx,c);met=metrics(ctx,rep,ctx.q,ctx.pairs);qu,hh=cuda_quality(ctx,c,rep,idx,mode,ctx.q,ctx.gt,tc,r,lk);row={**c,**met,**qu,'name':name,'resident_bytes':sum(inventory(idx).values()),'average_bits':sum(a*b for a,b in zip(c['bits'],c['dims']))/ctx.d};row.update(gates(row,ref,cap,nr,FP16[ds]-.002));rows.append(row);items[name]=(idx,mode);del rep;clear()
  funcs={name:(lambda q,i=i,m=m:__import__('baseline.stpq.p2_allocation_execution.api',fromlist=['search']).search(i,q,tc,r,lk,m)[0]) for name,(i,m) in items.items()};times=interleave(funcs,ctx.q,ctx.gt,sub/'comparison')
 for row in rows:row.update(next(t for t in times if t['name']==row['name']))
 dump(sub/'FORMAL_RESULTS.json',dict(rows=rows,selected=chosen,selection_sha256=sha(dest/'SELECTION_LOCK.json'),test_after_selection=True,finished=time.time()))
