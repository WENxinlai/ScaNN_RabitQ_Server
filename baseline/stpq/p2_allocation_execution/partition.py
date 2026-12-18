"""Fresh partition-specific PCA and coding; never reuse another partition's codes."""
from .engine import *
from baseline.stpq.fixed_cuvs_partition.native import Native
from baseline.spherical_cuda_p3b.trainer import fit
from .bench import stages

@torch.no_grad()
def set_partition(ctx,c,l,folder):
 ctx.c=c;ctx.labels=l.long();ctx.lenc=ctx.labels[ctx.mapping];ctx.order=torch.argsort(ctx.lenc,stable=True)
 counts=torch.bincount(ctx.lenc,minlength=len(c));ctx.offsets=torch.cat((torch.zeros(1,device='cuda',dtype=torch.long),counts.cumsum(0))).int()
 ctx.sorted_inverse=torch.empty_like(ctx.order);ctx.sorted_inverse[ctx.order]=torch.arange(len(ctx.order),device='cuda')
 t=sync_time();sample=np.random.default_rng(100).choice(len(ctx.mapping),100000,replace=False);ids=ctx.mapping[gpu(sample)]
 z=(ctx.x[ids]-c[ctx.labels[ids]]).double();ev,p=torch.linalg.eigh(z.T@z/len(z));ctx.p=p.flip(1).float();ctx.ev=ev.flip(0).cpu().numpy();del z,p
 pca_s=sync_time()-t;ctx.meta=dict(ctx.meta,eigenvalues=ctx.ev.tolist());ctx.cr=torch.empty(len(ctx.mapping),device='cuda',dtype=torch.float64)
 for st in range(0,len(ctx.mapping),16384):
  ix=ctx.mapping[st:st+16384];cc=c[ctx.labels[ix]];ctx.cr[st:st+len(ix)]=(cc.double()*(ctx.x[ix]-cc).double()).sum(1)
 folder.mkdir(parents=True,exist_ok=True);path=folder/'partition_pca.npz';assert not path.exists()
 np.savez(path,centers=c.cpu().numpy(),labels=l.cpu().numpy(),p=ctx.p.cpu().numpy(),eigenvalues=ctx.ev,sample_ids=sample)
 return dict(pca_s=pca_s,path=str(path),sha256=sha(path),centers_sha256=ah(c.cpu().numpy()),labels_sha256=ah(l.cpu().numpy()))

@torch.no_grad()
def run(ds):
 configure();lock();exclusive();dest=OUT/'p2_3'/ds;dest.mkdir(parents=True,exist_ok=True);ctx=Context(ds);ctx.test();origc=ctx.c.clone();origl=ctx.labels.clone();c=cfg(*FROZEN[ds]);tc,r,lk=BUDGET[ds]
 items={};quality={};native_obj=None;hits={}
 for partition_name in ['cuvs','spherical']:
  print('PARTITION',ds,partition_name,flush=True);times={}
  if partition_name=='spherical':
   fitted=fit(ctx.x,'b3_dual_stream_overlap',1.,False,8192);centers=fitted['centers'];labels=fitted['labels'];times['partition']=fitted['metadata'];del fitted
  else:centers=origc;labels=origl;times['partition']=dict(source='P1 frozen native partition; partition training not remeasured',total_partition_time=None)
  times.update(set_partition(ctx,centers,labels,CACHE/'partition'/ds/partition_name))
  empty=int((torch.bincount(ctx.lenc,minlength=len(ctx.c))==0).sum())
  if empty:
   cap=ctx.meta['cap_bytes'];nr=None
   times['native_reference_missing']=dict(empty_clusters=empty,reason='Existing cuVS quantize_batch_opt launches gridDim(num_points); empty cluster raises cudaErrorInvalidConfiguration. No core changes or cross-partition RMSE substitution.',cap_source='Original native partition cap; same-spherical-partition native reference unavailable')
  else:
   est,cap,inv=native(ctx);nr=native_rmse(ctx,est,ctx.q,ctx.pairs['gt']);del est;clear()
  fp,fp_s=full_index(ctx);rep,idx,mode,encode_s=build(ctx,c);met=metrics(ctx,rep,ctx.q,ctx.pairs);qu,hh=cuda_quality(ctx,c,rep,idx,mode,ctx.q,ctx.gt,tc,r,lk)
  row=dict(dataset=ds,partition=partition_name,**c,**met,**qu,resident_bytes=sum(inventory(idx).values()),inventory=inventory(idx),average_bits=sum(b*d for b,d in zip(c['bits'],c['dims']))/ctx.d,pca=times,encoding_s=encode_s,fp16_build_s=fp_s,native_rmse=nr,cap_bytes=cap,torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,E1=float(ctx.ev[:c['stage1_dim']].sum()/ctx.ev.sum()),spectrum=ctx.ev.tolist())
  fph=hit_counts(full_search(fp,ctx.q,tc).cpu().numpy(),ctx.gt);row.update(gates(row,float(fph.mean()/10),cap,nr,FP16[ds]-.002));quality[partition_name]=row;hits[partition_name]=hh['hits'];hits[partition_name+'_fp16']=fph
  items[partition_name+'_STPQ']=(idx,mode);items[partition_name+'_FP16']=(fp,None)
  if partition_name=='cuvs':
   native_obj=Native(ctx.x[ctx.mapping],len(ctx.c),False,ctx.c,ctx.lenc.to(torch.uint32));native_map=ctx.mapping;native_zeros=ctx.zeros
  del rep;clear()
 dump(dest/'QUALITY.json',quality);np.savez_compressed(dest/'PER_QUERY_HITS.npz',**hits);rows=[]
 for budget in TCS:
  funcs={}
  for name,(idx,mode) in items.items():
   funcs[name]=(lambda q,idx=idx:full_search(idx,q,budget)) if mode is None else (lambda q,idx=idx,mode=mode:search(idx,q,budget,r,lk,mode)[0])
   def native_fn(q):
    ids,dist,_=native_obj.search(q,budget)
    scores=1-dist*.5 if len(native_zeros) else -dist
    return ours.merge_zero(ids,scores,native_map,native_zeros,q)
  funcs['native_cuvs_individual']=native_fn
  res=interleave(funcs,ctx.q,ctx.gt,dest/f'tc{budget}')
  for row in res:row.update(dataset=ds,top_c=budget,R=r,local_k=lk)
  rows+=res;write_csv(dest/'RESULTS.csv',rows);print('PARTITION TIMED',ds,budget,flush=True)
 dump(dest/'STAGES.json',{name:stages(idx,ctx.q,tc,r,lk,mode) for name,(idx,mode) in items.items() if mode is not None})
 native_obj.close();dump(dest/'COMPLETE.json',dict(status='PASS',points=len(rows),finished=time.time(),gpu_uuid=exclusive()))
