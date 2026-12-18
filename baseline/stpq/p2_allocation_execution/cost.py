"""Default-seed independent A4 wall-clock reruns; no sensitivity work in timer."""
from .calibrate import *

@torch.no_grad()
def run(ds):
 configure();lock();exclusive();dest=OUT/'p2_1'/ds/'cost_remeasure';dest.mkdir(parents=True,exist_ok=True);opened,blocked=access_guard(dest);ctx=Context(ds)
 for method in ['A4_Hybrid','A4_Sample']:
  folder=dest/method;folder.mkdir(exist_ok=True)
  if (folder/'RESULT.json').exists():continue
  torch.cuda.reset_peak_memory_stats();t0=sync_time();est,cap,_=native(ctx);pool=shortlist(ctx.meta)['shortlist'];mapping=ctx.mapping.cpu().numpy();screen_ids,val_ids=sample_ids(mapping,100)
  if not pool:dump(folder/'RESULT.json',dict(status='INFEASIBLE',wall_s=sync_time()-t0,full_builds=0));continue
  qs=ctx.x[gpu(screen_ids).long()];sgt=exact_gt(ctx,qs,gpu(screen_ids).long());baseids=np.unique(np.r_[np.random.default_rng(100).choice(mapping,100000,replace=False),sgt.ravel(),screen_ids]);sc=subset(ctx,baseids);local=np.full(ctx.n,-1,np.int64);local[baseids]=np.arange(len(baseids));screen=[]
  for c in pool:
   rep,idx,mode,sec=build(sc,c);qu,hh,mse=quality(sc,c,rep,idx,mode,qs,local[sgt],gpu(local[screen_ids]).long());screen.append(dict(config=c,coverage=qu['coverage'],rmse=float(np.sqrt(mse.mean())),nmse=nmse(sc,rep)));del rep,idx;clear()
  del sc;clear();screen.sort(key=lambda r:(-r['coverage'],r['rmse'],r['nmse'],r['config']['shape_id']));models={};reps={}
  for row in screen[:3 if method=='A4_Hybrid' else 1]:
   c=row['config'];rep,idx,mode,sec=build(ctx,c);models[c['shape_id']]=(idx,mode);reps[c['shape_id']]=(c,rep)
  gp=[];qp=[];fh=[];last=0;records=[];good=[]
  for count in [512,2048]:
   ids=gpu(val_ids[last:count]).long();qq=ctx.x[ids];gg=exact_gt(ctx,qq,ids);gp.append(gg);qp.append(qq);fp=Scanner(ctx,qq,ids).reference();fh.extend(hit_counts(fp,gg));gt=np.concatenate(gp);q=torch.cat(qp);vid=gpu(val_ids[:count]).long();nr=native_rmse(ctx,est,q,gt);good=[]
   for name,(idx,mode) in models.items():
    c,rep=reps[name];qu,hh,mse=quality(ctx,c,rep,idx,mode,q,gt,vid);u=upper_bound((np.array(fh)-hh['hits'])/10);passed=u<=.002+1e-12 and qu['coverage']>=np.mean(fh)/10-.002-1e-12 and np.sqrt(mse.mean())<=nr
    records.append(dict(shape_id=name,count=count,upper=u,passed=bool(passed)))
    if passed:good.append(name)
   if good or count==2048:break
   last=count
  tt=timings(ctx,models,q[:512],gpu(val_ids[:512]).long(),folder/'timing');selected=max(good,key=lambda n:tt[n]['deployment_qps']) if good else None
  wall=sync_time()-t0;dump(folder/'RESULT.json',dict(status='PASS' if selected else 'REJECT',selected=selected,count=count,wall_s=wall,full_builds=len(models),records=records,torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,gpu_uuid=exclusive(),boundary='GPU FP32 base and cached PCA ready -> finalized selection, including native reference, GT, screening, encoding, validation, bootstrap and timing; no sensitivity work'))
  del models,reps,rep,idx,est;clear()
 # Separate fresh PCA plus one full representation, never modifying the frozen PCA cache.
 pool=shortlist(ctx.meta)['shortlist']
 if pool:
  t=sync_time();ids=ctx.mapping[gpu(np.random.default_rng(100).choice(len(ctx.mapping),100000,replace=False))];z=(ctx.x[ids]-ctx.c[ctx.labels[ids]]).double();ev,p=torch.linalg.eigh(z.T@z/len(z));ctx.p=p.flip(1).float();pca=sync_time()-t;del z,p
  rep,idx,mode,sec=build(ctx,pool[0]);dump(dest/'FRESH_BUILD.json',dict(config=pool[0],pca_s=pca,encode_layout_s=sec,total_s=pca+sec,scope='Declared first candidate; independent fresh PCA build, not test-selected',torch_peak_mib=torch.cuda.max_memory_allocated()/2**20));del rep,idx
 dump(dest/'COMPLETE.json',dict(status='PASS',finished=time.time()));dump(dest/'ACCESS_AUDIT.json',dict(opened=opened,blocked=blocked))
