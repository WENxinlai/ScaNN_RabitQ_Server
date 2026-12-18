"""A4 base-only screening and independent full-index CUDA validation."""
import copy,sys
from .engine import *
from .candidates import shortlist,sample_ids,upper_bound
from .data import exact_gt
from .evaluate import native_rmse
from .allocator import select_pool
from baseline.stpq.p1_method_validation.calibration import access_guard,errors
from baseline.stpq.equal_bit_p06.codec import decode

def subset(ctx,ids):
 z=copy.copy(ctx);ix=gpu(ids).long();z.x=ctx.x[ix];z.labels=ctx.labels[ix];z.n=len(ix);z.mapping=torch.arange(z.n,device='cuda');z.zeros=torch.empty(0,device='cuda',dtype=torch.long);z.inverse=z.mapping;z.lenc=z.labels
 z.order=torch.argsort(z.lenc,stable=True);counts=torch.bincount(z.lenc,minlength=len(z.c));z.offsets=torch.cat((torch.zeros(1,device='cuda',dtype=torch.long),counts.cumsum(0))).int();z.sorted_inverse=torch.empty_like(z.order);z.sorted_inverse[z.order]=torch.arange(z.n,device='cuda')
 z.cr=ctx.cr[ctx.inverse[ix]];z.eval_ids=np.random.default_rng(100).choice(z.n,min(10000,z.n),replace=False);z.meta=dict(ctx.meta,n=z.n,nonzero_n=z.n)
 return z

@torch.no_grad()
def nmse(ctx,rep):
 ix=gpu(ctx.eval_ids).long();r=(ctx.x[ctx.mapping[ix]]-ctx.c[ctx.lenc[ix]]).double();hat=torch.zeros_like(r)
 for col,part in zip(rep['cols'],rep['reps']):hat+=decode(part,ix).double()@col.double().T
 return float((r-hat).square().sum()/r.square().sum())

@torch.no_grad()
def quality(ctx,c,rep,idx,mode,q,gt,ids):
 tc,r,lk=BUDGET[ctx.ds];ex=ctx.sorted_inverse[ctx.inverse[ids]].int()
 qu,hh=cuda_quality(ctx,c,rep,idx,mode,q,gt,tc,r,lk,exclude=ex);mse=errors(ctx,rep,q,gt)
 return qu,hh,mse

@torch.no_grad()
def timings(ctx,models,q,ids,path):
 tc,r,lk=BUDGET[ctx.ds];ex=ctx.sorted_inverse[ctx.inverse[ids]].int()
 cal={n:(lambda x,i=i,m=m:search(i,x,tc,r,lk,m,exclude=ex)[0]) for n,(i,m) in models.items()}
 a=interleave(cal,q,None,path/'calibration_batch')
 batch=1000 if ctx.ds=='GIST' else 10000;dq=q.repeat(((batch+len(q)-1)//len(q),1))[:batch].contiguous()
 # Timing only, regular production execution: self ID remains in work but no quality is inferred.
 dep={n:(lambda x,i=i,m=m:search(i,x,tc,r,lk,m)[0]) for n,(i,m) in models.items()}
 b=interleave(dep,dq,None,path/'deployment_batch')
 return {r['name']:dict(calibration_qps=r['qps'],deployment_qps=next(v['qps'] for v in b if v['name']==r['name'])) for r in a}

@torch.no_grad()
def run(ds):
 configure();lock();exclusive();dest=OUT/'p2_1'/ds;dest.mkdir(parents=True,exist_ok=True);opened,blocked=access_guard(dest)
 start=sync_time();ctx=Context(ds);est,cap,inv=native(ctx);setup_s=sync_time()-start;pool=shortlist(ctx.meta)
 # Shapes only: no historical quality or selection records accessed.
 oracle={c['shape_id']:c for c in pool['oracle']}
 for c in pool['shortlist']:oracle[c['shape_id']]=c
 if ds in FORMAL:
  for name,bits,dims in FORMAL[ds]:
   if name!='B4':cc=cfg(bits,dims);oracle[cc['shape_id']]=cc
 if ds=='OPENAI':cc=cfg([16,8,4],[256,768,512]);oracle[cc['shape_id']]=cc
 candidate=dict(pool);candidate.update(oracle=list(oracle.values()),meta=ctx.meta,locked_at=time.time(),experiment_sha256=sha(OUT/'EXPERIMENT_LOCK.json'))
 dump(dest/'CANDIDATE_LOCK.json',candidate)
 selections=[];allrecords=[];mapping=ctx.mapping.cpu().numpy()
 for seed in ([100] if os.environ.get('STPQ_P2_MAIN_SEED_ONLY')=='1' else [100,42,2026]):
  sd=dest/f'seed{seed}';sd.mkdir(exist_ok=True);t0=sync_time();screen_ids,val_ids=sample_ids(mapping,seed);assert not np.intersect1d(screen_ids,val_ids).size
  if not pool['shortlist']:
   selections.append(dict(seed=seed,method='A4_Hybrid',rule='bonferroni',selected=None,status='INFEASIBLE',reason='No spectral dual-template candidate',wall_s=sync_time()-t0,full_builds=0));continue
  qs=ctx.x[gpu(screen_ids).long()];t=sync_time();sgt=exact_gt(ctx,qs,gpu(screen_ids).long());gt_s=sync_time()-t
  sampled=np.random.default_rng(100).choice(mapping,100000,replace=False);baseids=np.unique(np.r_[sampled,sgt.ravel(),screen_ids]);sc=subset(ctx,baseids)
  local=np.full(ctx.n,-1,np.int64);local[baseids]=np.arange(len(baseids));lgt=local[sgt];ex=gpu(local[screen_ids]).long();screen=[]
  t=sync_time()
  for c in pool['shortlist']:
   rep,idx,mode,enc=build(sc,c);qu,hh,mse=quality(sc,c,rep,idx,mode,qs,lgt,ex)
   row=dict(config=c,screen_coverage=qu['coverage'],screen_rmse=float(np.sqrt(mse.mean())),screen_nmse=nmse(sc,rep),encode_s=enc)
   screen.append(row);del rep,idx;clear()
  screen_s=sync_time()-t;screen.sort(key=lambda v:(-v['screen_coverage'],v['screen_rmse'],v['screen_nmse'],v['config']['shape_id']))
  dump(sd/'SCREEN.json',dict(rows=screen,screen_ids_sha256=ah(screen_ids),validation_ids_sha256=ah(val_ids),sample_base_sha256=ah(baseids),augmented_neighbors=True,gt_s=gt_s,screen_s=screen_s))
  del sc;clear();models={};reps={};build_times={}
  for sr in screen[:3]:
   c=sr['config'];rep,idx,mode,sec=build(ctx,c);name=c['shape_id'];models[name]=(idx,mode);reps[name]=(c,rep);build_times[name]=sec
  full_count=len(models);assert full_count<=3;records=[];fp_hits=[];gt_parts=[];query_parts=[];last=0;reference_s=0.;fullquality_s=0.;bound_s=0.
  for count in [512,2048]:
   vid=gpu(val_ids[last:count]).long();qq=ctx.x[vid];t=sync_time();gg=exact_gt(ctx,qq,vid);gt_s+=sync_time()-t
   gt_parts.append(gg);query_parts.append(qq);gt=np.concatenate(gt_parts);q=torch.cat(query_parts);ids=gpu(val_ids[:count]).long()
   t=sync_time();fp=Scanner(ctx,qq,vid).reference();fp_hits.extend(hit_counts(fp,gg).tolist());nr=native_rmse(ctx,est,q,gt);reference_s+=sync_time()-t
   for name,(idx,mode) in models.items():
    c,rep=reps[name];t=sync_time();qu,hh,mse=quality(ctx,c,rep,idx,mode,q,gt,ids);fullquality_s+=sync_time()-t;diff=(np.array(fp_hits)-hh['hits'])/10
    t=sync_time();u=upper_bound(diff);plain=upper_bound(diff,.05);bound_s+=sync_time()-t;ref=float(np.mean(fp_hits)/10)
    common=qu['coverage']>=ref-.002-1e-12 and np.sqrt(mse.mean())<=nr and sum(inventory(idx).values())<=cap
    row=dict(seed=seed,count=count,shape_id=name,**qu,fp16_recall=ref,loss=float(diff.mean()),upper95=plain,upper_bonferroni=u,neighbor_rmse=float(np.sqrt(mse.mean())),native_rmse=nr,
     point_pass=bool(common and diff.mean()<=.002+1e-12),unadjusted_pass=bool(common and plain<=.002+1e-12),bonferroni_pass=bool(common and u<=.002+1e-12),encode_s=build_times[name],resident_bytes=sum(inventory(idx).values()))
    records.append(row);np.savez_compressed(sd/f'{name}_n{count}.npz',hits=hh['hits'],coverage=hh['coverage'],fp16_hits=np.array(fp_hits),mse=mse,ids=val_ids[:count])
   last=count
   if count==512:
    # Complete2048 is a separately reported diagnostic when the strict algorithm stops early.
    early=any(r['bonferroni_pass'] for r in records if r['count']==512);main_checkpoint=sync_time()-t0
  t=sync_time();tt=timings(ctx,models,q[:512],gpu(val_ids[:512]).long(),sd/'timing');timing_s=sync_time()-t
  for row in records:row.update(tt[row['shape_id']])
  for rule,key in [('point','point_pass'),('unadjusted','unadjusted_pass'),('bonferroni','bonferroni_pass')]:
   for method,names in [('A4_Hybrid',set(models)),('A4_Sample',{screen[0]['config']['shape_id']})]:
    good=[v for v in records if v['count']==512 and v['shape_id'] in names and v[key]];look=512
    if not good:look=2048;good=[v for v in records if v['count']==2048 and v['shape_id'] in names and v[key]]
    best=max(good,key=lambda v:(v['deployment_qps'],v['shape_id'])) if good else None
    selections.append(dict(seed=seed,method=method,rule=rule,selected=best['shape_id'] if best else None,status='PASS' if best else 'FAIL',count=look,full_builds=full_count if method=='A4_Hybrid' else 1,wall_s=(main_checkpoint if look==512 else sync_time()-t0-timing_s)+timing_s,actual_worker_wall_s=sync_time()-t0,scope='Shared validation run; per-method attributed cost separately; extra2048 diagnostic excluded if early accepted'))
  dump(sd/'RECORDS.json',records);write_csv(sd/'RECORDS.csv',records);allrecords.extend(records)
  dump(sd/'COST.json',dict(setup_s=setup_s,gt_s=gt_s,screen_s=screen_s,full_encoding_s=sum(build_times.values()),reference_s=reference_s,quality_s=fullquality_s,confidence_cpu_s=bound_s,timing_s=timing_s,wall_s=sync_time()-t0,main_512_checkpoint_s=main_checkpoint,full_builds=full_count,torch_peak_mib=torch.cuda.max_memory_allocated()/2**20))
  del models,reps,idx,rep;clear()
 dump(dest/'SELECTION_LOCK.json',dict(selections=selections,locked_at=time.time(),candidate_lock_sha256=sha(dest/'CANDIDATE_LOCK.json'),query_or_gt_read=False));(dest/'SELECTION_LOCK.sha256').write_text(sha(dest/'SELECTION_LOCK.json')+'\n')
 dump(dest/'FILE_ACCESS_AUDIT.json',dict(opened=sorted(set(opened)),blocked=blocked,formal_query_read=False));dump(dest/'COMPLETE.json',dict(status='PASS',seeds=3,finished=time.time()))
