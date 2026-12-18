"""Base-only calibration worker. Formal query/GT access is blocked in this process."""
import gc,sys,os,time,traceback
import torch
from .common import *
from .data import Context,gpu,exact_gt,inventory
from .allocator import select_pool
from .evaluate import Scanner,native,native_rmse,hit_counts
from .api import search
from .bench import exclusive
from baseline.stpq.equal_bit_p06.codec import dot

@torch.no_grad()
def errors(ctx,rep,q,gt):
 qr=[q@col for col in rep['cols']];sse=np.zeros(len(q));dbs=gt.reshape(-1);k=gt.shape[1]
 for st in range(0,len(dbs),2048):
  db=gpu(dbs[st:st+2048]).long();qi=gpu(np.arange(st,st+len(db))//k).long();rows=ctx.inverse[db];valid=rows>=0;rows=rows.clamp_min(0)
  pred=(q[qi]*ctx.c[ctx.labels[db]]).sum(1)
  for qq,part in zip(qr,rep['reps']):pred+=(qq[qi]*part[rows].float()).sum(1) if isinstance(part,torch.Tensor) else dot(qq[qi],part,rows)
  pred+=rep['bh'][rows].float()+rep['bd'][rows].float();pred=torch.where(valid,pred,0);err=(pred.double()-(q[qi]*ctx.x[db]).sum(1).double()).square().cpu().numpy()
  np.add.at(sse,np.arange(st,st+len(db))//k,err)
 return sse/k

def access_guard(dest):
 opened=[];blocked=[]
 def hook(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes)):return
  p=Path(args[0]).resolve();mode=args[1];writing=isinstance(mode,str) and any(c in mode for c in 'wax+')
  if not isinstance(mode,str):writing=bool(args[2]&3)
  if writing:return
  s=str(p).lower()
  if p.suffix in ['.npy','.npz','.json','.csv','.md']:
   denied=any(x in p.name.lower() for x in ['query','test','gt','pairs','recall','shortlist']) or (p.name in ['REPORT.md','QUALITY.json','BENCH_RESULTS.csv'])
   if denied:blocked.append(str(p));raise PermissionError('Base-only calibration cannot read query/GT/quality: '+str(p))
   opened.append(str(p))
 sys.addaudithook(hook)
 try:open('/home/lwx/.cache/forbidden_test_query.npy','rb')
 except PermissionError:pass
 return opened,blocked

@torch.no_grad()
def run(ds):
 configure();lock();exclusive();dest=OUT/'p1_3'/ds;dest.mkdir(parents=True,exist_ok=True);opened,blocked=access_guard(dest);start=sync_time();ctx=Context(ds)
 est,cap,inv=native(ctx);native_build=sync_time()-start
 allrows,pool,top1,baselines,oracle,targets=select_pool(ctx.meta)
 # Oracle additions are declared shapes only, never read historical quality.
 if ds in FORMAL:
  from baseline.stpq.p2a_validation.allocator import resident
  for name,bits,dims in FORMAL[ds]:
   if name=='B4':continue
   c=cfg(bits,dims);c['resident_bytes']=resident(ctx.meta,dims,bits);oracle[c['shape_id']]=c
 lockdata=dict(dataset=ds,meta=ctx.meta,candidates=pool,top1=top1,baselines=baselines,oracle=list(oracle.values()),targets=targets,experiment_lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json'),locked_at=time.time(),query_or_gt_read=False)
 path=dest/'CANDIDATE_LOCK.json'
 if path.exists():assert read(path)['candidates']==pool
 else:dump(path,lockdata)
 write_csv(dest/'ALL_BASE_CANDIDATES.csv',allrows)
 if not oracle:
  dump(dest/'SELECTION_LOCK.json',dict(dataset=ds,status='INFEASIBLE',reason='No payload/storage/shape-feasible candidate',selections=[],locked_at=time.time()));dump(dest/'COMPLETE_CALIBRATION.json',dict(status='PASS',method_status='INFEASIBLE'));return
 pids=[];groups=[]
 for seed,n in [(100,2048),(42,512),(2026,512)]:
  ids=np.random.default_rng(seed).choice(len(ctx.mapping),n,replace=False);offset=len(pids);pids.extend(ctx.mapping[gpu(ids).long()].cpu().tolist())
  for count in ([128,512,2048] if seed==100 else [512]):groups.append(dict(seed=seed,count=count,start=offset,end=offset+count))
 pids=gpu(np.array(pids)).long();q=ctx.x[pids].clone();ctx.q=q;cache=CACHE/ds;cache.mkdir(parents=True,exist_ok=True);gtpath=cache/'pseudo_neighbors.npz';t=sync_time()
 if gtpath.exists():z=np.load(gtpath);assert ah(z['ids'])==ah(pids.cpu().numpy());gt=z['neighbors']
 else:gt=exact_gt(ctx,q,pids);np.savez(gtpath,ids=pids.cpu().numpy(),neighbors=gt)
 gt_s=sync_time()-t;assert not np.any(gt==pids.cpu().numpy()[:,None]);scanner=Scanner(ctx,q,pids);t=sync_time();fp16ids=scanner.reference();fp16hits=hit_counts(fp16ids,gt);fp16_s=sync_time()-t
 native_refs=[]
 for g in groups:
  sl=slice(g['start'],g['end']);native_refs.append(native_rmse(ctx,est,q[sl],gt[sl]))
 del est;gc.collect();torch.cuda.empty_cache()
 dump(dest/'BASE_REFERENCE.json',dict(groups=groups,native_rmse=native_refs,fp16_recalls=[float(fp16hits[g['start']:g['end']].mean()/10) for g in groups],gt_generation_s=gt_s,fp16_reference_s=fp16_s,native_build_s=native_build,cap_bytes=cap,native_inventory=inv,pseudo_ids_sha256=ah(pids.cpu().numpy()),pseudo_gt_sha256=ah(gt),candidate_count_top3=len(pool),candidate_count_top1=len(top1)))
 tc,r,lk=BUDGET[ds];exclude=ctx.sorted_inverse[ctx.inverse[pids]].int();records=[]
 # Encode the declared oracle union now, but its metrics never enter A3 if outside the generated pool.
 for c in oracle.values():
  name=c['shape_id'];folder=dest/'candidates'/name;folder.mkdir(parents=True,exist_ok=True)
  if (folder/'RESULT.json').exists():records.append(read(folder/'RESULT.json'));continue
  print('CALIBRATE',ds,name,flush=True);exclusive();t=sync_time();rep=ctx.materialize(c);idx=ctx.index(c,rep,0);encode_s=sync_time()-t;t=sync_time()
  out,_,extra=search(idx,q,tc,r,lk,0,details=True,exclude=exclude);ci=extra['candidates'].long();ci_orig=ctx.mapping[ctx.order[ci.clamp_min(0)]];ci_orig.masked_fill_(ci<0,-1);ci_np=ci_orig.cpu().numpy()
  offline=scanner.rerank(rep,ci_np);offhits=hit_counts(offline,gt);h=hit_counts(out.cpu().numpy(),gt);mode=0
  if abs(float(h.mean()-offhits.mean()))*10>.02+1e-12:
   mode=2;idx['beta_aux']=rep['bt'][ctx.order].contiguous();out,_,_=search(idx,q,tc,r,lk,mode,exclude=exclude);h=hit_counts(out.cpu().numpy(),gt)
  coverage=hit_counts(ci_np,gt);mse=errors(ctx,rep,q,gt);quality_s=sync_time()-t;vals=[]
  for j,g in enumerate(groups):
   sl=slice(g['start'],g['end']);rec=float(h[sl].mean()/10);cov=float(coverage[sl].mean()/10);ref=float(fp16hits[sl].mean()/10);rmse=float(np.sqrt(mse[sl].mean()));dur=[];qq=q[sl].contiguous();ee=exclude[sl].contiguous();t=sync_time()
   for _ in range(10):
    exclusive()
    for warm in range(2):search(idx,qq,tc,r,lk,mode,exclude=ee)
    st=sync_time()
    for repeat in range(3):search(idx,qq,tc,r,lk,mode,exclude=ee)
    dur.append((sync_time()-st)/3)
   vals.append(dict(**g,recall=rec,coverage=cov,fp16_recall=ref,loss_pp=(ref-rec)*100,neighbor_rmse=rmse,native_rmse=native_refs[j],seconds=float(np.median(dur)),group_seconds=dur,timing_s=sync_time()-t,quality_pass=rec>=ref-.002-1e-12 and cov>=ref-.002-1e-12 and rmse<=native_refs[j]))
  record=dict(config=c,mode=mode,groups=vals,encode_s=encode_s,quality_s=quality_s,storage_inventory=inventory(idx),resident_bytes=sum(inventory(idx).values()),pstar_sha256=rep['pstar_sha256'],torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,finished=time.time())
  dump(folder/'RESULT.json',record);records.append(record);del rep,idx,extra,ci,ci_orig,out;gc.collect();torch.cuda.empty_cache()
 selections=[];poolids={c['shape_id'] for c in pool}
 for j,g in enumerate(groups):
  for generator,allowed in [('Top3',poolids),('Top1',set(top1))]:
   good=[v for v in records if v['config']['shape_id'] in allowed and v['groups'][j]['quality_pass']]
   best=min(good,key=lambda v:(v['groups'][j]['seconds'],v['config']['shape_id'])) if good else None
   selections.append(dict(**g,generator=generator,status='PASS' if best else 'FAIL',selected=None if best is None else best['config']['shape_id'],selected_metrics=None if best is None else best['groups'][j],eligible=len(good)))
 selection=dict(dataset=ds,selections=selections,locked_at=time.time(),query_or_gt_read=False,candidate_lock_sha256=sha(path),calibration_total_s=sync_time()-start)
 dump(dest/'SELECTION_LOCK.json',selection);(dest/'SELECTION_LOCK.sha256').write_text(sha(dest/'SELECTION_LOCK.json')+'\n');dump(dest/'FILE_ACCESS_AUDIT.json',dict(opened=sorted(set(opened)),blocked=blocked,formal_query_or_gt_read=False));dump(dest/'COMPLETE_CALIBRATION.json',dict(status='PASS',candidates=len(records),finished=time.time()))
if __name__=='__main__':run(sys.argv[1])
