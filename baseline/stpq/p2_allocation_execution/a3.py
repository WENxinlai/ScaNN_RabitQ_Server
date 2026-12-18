"""Fresh same-card A3 cost baselines, with original and A4-matched pools."""
from .calibrate import *

def cpu_index(idx):return {k:(v.cpu() if isinstance(v,torch.Tensor) else v) for k,v in idx.items()}
def gpu_index(idx):
 z={k:(v.cuda() if isinstance(v,torch.Tensor) else v) for k,v in idx.items()}
 if z['mid'].shape[1]==0:z['scale_mid']=z['scale0']
 return z

@torch.no_grad()
def run(ds):
 configure();lock();exclusive();dest=OUT/'p2_1'/ds/'a3_remeasure';dest.mkdir(parents=True,exist_ok=True);opened,blocked=access_guard(dest);ctx=Context(ds)
 for variant in ['original_pool','matched_A4_pool']:
  vd=dest/variant;vd.mkdir(exist_ok=True)
  if (vd/'COMPLETE.json').exists():continue
  t0=sync_time();est,cap,inv=native(ctx);pool=shortlist(ctx.meta);candidates=pool['p1_pool'] if variant=='original_pool' else pool['shortlist']
  if not candidates:dump(vd/'COMPLETE.json',dict(status='PASS',method_status='INFEASIBLE',wall_s=sync_time()-t0));continue
  ids=ctx.mapping[gpu(np.random.default_rng(100).choice(len(ctx.mapping),512,replace=False)).long()];q=ctx.x[ids];t=sync_time();gt=exact_gt(ctx,q,ids);gt_s=sync_time()-t;t=sync_time();fp=Scanner(ctx,q,ids).reference();fh=hit_counts(fp,gt);nr=native_rmse(ctx,est,q,gt);reference_s=sync_time()-t;del est;clear();rows=[];indexes={};modes={}
  for c in candidates:
   rep,idx,mode,enc=build(ctx,c);t=sync_time();qu,hh,mse=quality(ctx,c,rep,idx,mode,q,gt,ids);sec=sync_time()-t;rmse=float(np.sqrt(mse.mean()))
   rows.append(dict(**c,**qu,neighbor_rmse=rmse,native_rmse=nr,quality_pass=bool(qu['recall']>=fh.mean()/10-.002-1e-12 and qu['coverage']>=fh.mean()/10-.002-1e-12 and rmse<=nr),encoding_s=enc,quality_s=sec))
   indexes[c['shape_id']]=cpu_index(idx);modes[c['shape_id']]=mode;del rep,idx;clear();print('A3',ds,variant,c['shape_id'],flush=True)
  tc,r,lk=BUDGET[ds];ex=ctx.sorted_inverse[ctx.inverse[ids]].int();batch=1000 if ds=='GIST' else 10000;dq=q.repeat(((batch+511)//512,1))[:batch].contiguous();raw=[];t=sync_time();names=list(indexes)
  for rnd in range(5):
   for direction,order in [('forward',names),('reverse',names[::-1])]:
    for name in order:
     idx=gpu_index(indexes[name]);exclusive()
     for qname,qq,ee in [('calibration',q,ex),('deployment',dq,None)]:
      for _ in range(2):search(idx,qq,tc,r,lk,modes[name],exclude=ee)
      st=sync_time()
      for _ in range(3):search(idx,qq,tc,r,lk,modes[name],exclude=ee)
      raw.append(dict(name=name,round=rnd,direction=direction,batch=qname,seconds=(sync_time()-st)/3))
     del idx;clear()
  timing_s=sync_time()-t
  for row in rows:
   row['qps_calibration']=512/float(np.median([z['seconds'] for z in raw if z['name']==row['shape_id'] and z['batch']=='calibration']))
   row['qps_deployment']=batch/float(np.median([z['seconds'] for z in raw if z['name']==row['shape_id'] and z['batch']=='deployment']))
  good=[r for r in rows if r['quality_pass']];best=max(good,key=lambda r:r['qps_calibration']) if good else None
  dump(vd/'RAW.json',raw);dump(vd/'RESULTS.json',rows);write_csv(vd/'RESULTS.csv',rows);dump(vd/'COMPLETE.json',dict(status='PASS',selected=best['shape_id'] if best else None,wall_s=sync_time()-t0,gt_s=gt_s,reference_s=reference_s,timing_s=timing_s,encoding_s=sum(r['encoding_s'] for r in rows),quality_s=sum(r['quality_s'] for r in rows),count=len(rows),torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,gpu_uuid=exclusive()))
  del indexes;clear()
 dump(dest/'ACCESS_AUDIT.json',dict(opened=sorted(set(opened)),blocked=blocked));dump(dest/'COMPLETE.json',dict(status='PASS',finished=time.time()))
