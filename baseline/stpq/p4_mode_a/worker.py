"""P4 full curves and independently locked winner retests on one exclusive GPU."""
from .engine import *
from .bench import stages
from baseline.stpq.fixed_cuvs_partition.native import Native
import sys,traceback

def move(idx,device):
 memo={};out={}
 for k,v in idx.items():
  if isinstance(v,torch.Tensor):
   if id(v) not in memo:memo[id(v)]=v.to(device)
   out[k]=memo[id(v)]
  else:out[k]=v
 return out

def select(rows,cap,ds):
 targets=[.95,.95814,.97] if ds.startswith('LAION') else [.95,.97];chosen=set();sels=[]
 for factor in CAPS:
  for t in targets:
   for fam in ['A','B']:
    good=[r for r in rows if r['family']==fam and r['resident_bytes']<=cap*factor and r['recall']>=t]
    best=max(good,key=lambda z:z['qps']) if good else None
    sels.append(dict(cap=factor,target=t,family=fam,point_id=None if best is None else best['point_id'],status='INFEASIBLE' if best is None else 'SELECTED'))
    if best:chosen.add(best['point_id'])
 for t in targets:
  good=[r for r in rows if r['config_id']=='cuVS individual' and r['recall']>=t];best=max(good,key=lambda z:z['qps']) if good else None
  sels.append(dict(cap=None,target=t,family='cuVS',point_id=None if best is None else best['point_id'],status='INFEASIBLE' if best is None else 'SELECTED'))
  if best:chosen.add(best['point_id'])
 # Same-boundary and same-rate comparisons fixed at main tc/R; LAION migration points fixed in advance.
 fixed=[]
 if ds=='DEEP256':fixed=[('A_64_64_128',64,128),('B_64_64_128',64,128)]
 if ds=='DBPEDIA':fixed=[('A_256_512_768',64,128),('B_128_128_1280',64,128)]
 if ds.startswith('LAION'):fixed=[('A950',48,128),('A950',64,128),('A950',96,256),('cuVS individual',32,0),('cuVS individual',48,0)]
 for name,tc,r in fixed:
  keys=[v['point_id'] for v in rows if v['config_id']==name and v['top_c']==tc and v['R']==r];chosen.update(keys)
 return sels,sorted(chosen)

@torch.no_grad()
def main():
 ds=sys.argv[1];configure();require_approval();lock();exclusive();root=OUT/ds;root.mkdir(exist_ok=True)
 assert read(OUT/'SMOKE_INDEPENDENT.json')['status']=='PASS'
 ctx=Context(ds);configs=CONFIGS[ds];tc0,r0,lk=BUDGET[ds];started=time.time()
 dump(root/'STATUS.json',dict(state='ENCODING',pid=os.getpid(),gpu_uuid=exclusive(),started=started))
 est,cap,inv=native(ctx);nr=native_rmse(ctx,est,ctx.q,ctx.pairs['gt']);del est;clear()
 dump(root/'NATIVE_ERROR_REFERENCE.json',dict(neighbor_rmse=nr,resident_bytes=cap,inventory=inv,retained_build_workspace_bytes=sum(x['bytes'] for x in inv if x['kind']!='index'),storage_convention='P3 query-required index bytes plus ID/zero maps; retained non-index construction workspace reported separately'))
 full,_=full_index(ctx);full_cpu=move(full,'cpu');del full;clear();pool={};quality={};memory=[];fails=[];scanner=Scanner(ctx,ctx.q)
 def fail(phase,point,e):
  fails.append(dict(phase=phase,point=point,error=repr(e),traceback=traceback.format_exc(),time=time.time()));dump(root/'FAILURES.json',fails);print('FAIL',phase,point,repr(e),flush=True)
 for c in configs:
  name=c['config_id'];dest=root/'quality'/name;dest.mkdir(parents=True,exist_ok=True)
  try:
   print('BUILD',name,flush=True);rep=ctx.materialize(c);backend='production_b' if name=='B3' else 'packed';idx=ctx.index(c,rep,0,backend)
   iv=inventory(idx);rb=sum(iv.values());memory.extend(dict(config_id=name,tensor=k,bytes=v) for k,v in iv.items())
   if (dest/'RESULT.json').exists():
    rec=read(dest/'RESULT.json');assert rec['pstar_sha256']==rep['pstar_sha256'] and rec['resident_bytes']==rb
   else:
    met=metrics(ctx,rep,ctx.q,ctx.pairs);qu,hits=cuda_quality(ctx,c,rep,idx,0,ctx.q,ctx.gt,tc0,r0,lk)
    _,ii=scanner.scan(rep['head'],(ctx.q@rep['p'][:,:c['stage1_dim']]).half(),rep['bh']);offline=scanner.rerank(rep,ii);oh=hit_counts(offline,ctx.gt);oc=hit_counts(ii,ctx.gt)
    np.savez_compressed(dest/'PER_QUERY_HITS.npz',**hits,offline_hits=oh,offline_coverage=oc)
    rec=dict(**c,**met,**qu,resident_bytes=rb,resident_mib=rb/2**20,resident_ratio=rb/cap,neighbor_ratio=met['neighbor_rmse']/nr,backend=backend,mode=0,pstar_sha256=rep['pstar_sha256'],orthogonality=rep['orthogonality'],inventory=iv,offline_recall=float(oh.mean()/10),offline_coverage=float(oc.mean()/10),cuda_minus_offline_pp=(qu['recall']-oh.mean()/10)*100,E1=float(ctx.ev[:c['stage1_dim']].sum()/ctx.ev.sum()),build_s=rep['build_s'])
    dump(dest/'RESULT.json',rec)
   quality[name]=rec;pool[name]=move(idx,'cpu');del idx,rep;clear();print('BUILT',name,rec['recall'],flush=True)
  except Exception as e:
   fail('build',name,e)
   if 'CUDA' in str(e) and not isinstance(e,torch.cuda.OutOfMemoryError):raise
   clear()
 write_csv(root/'MEMORY_BREAKDOWN.csv',memory);dump(root/'QUALITY.json',quality);del scanner;clear()
 native_obj=Native(ctx.x[ctx.mapping],len(ctx.c),False,ctx.c,ctx.lenc.to(torch.uint32));pool['Full FP16']=full_cpu;current={};loaded={};resident={}
 ninv=native_obj.inventory();assert sum(z['bytes'] for z in ninv if z['kind']=='index')+ctx.mapping.numel()*8+ctx.zeros.numel()*8==cap
 def get_index(name):
  if current.get('staging',True):
   if loaded.get('name')!=name:loaded.clear();clear();loaded.update(name=name,index=move(pool[name],'cuda'))
   return loaded['index']
  return resident[name]
 def fn_for(p):
  name=p['config_id'];tc=p['top_c'];r=p['R']
  if name=='cuVS individual':
   def f(q):
    ids,dist,_=native_obj.search(q,tc);return ours.merge_zero(ids,-dist,ctx.mapping,ctx.zeros,q)
   return f
  idx=get_index(name)
  return (lambda q:full_search(idx,q,tc)) if name=='Full FP16' else (lambda q:search(idx,q,tc,r,lk,0)[0])
 def run_group(points,dest):
  dest.mkdir(parents=True,exist_ok=True);rp=dest/'RAW.json';raw=read(rp) if rp.exists() else [];done={(v['round'],v['direction'],v['point_id']) for v in raw};bad=set()
  hp=dest/'PER_QUERY_HITS';hp.mkdir(exist_ok=True)
  for rnd in range(5):
   for direction,order in [('forward',points),('reverse',points[::-1])]:
    for p in order:
     key=p['point_id']
     if (rnd,direction,key) in done or key in bad:continue
     try:
      exclusive();fn=fn_for(p)
      for _ in range(2):fn(ctx.q)
      t=sync_time()
      for _ in range(3):ids=fn(ctx.q)
      sec=(sync_time()-t)/3;exclusive();hh=hit_counts(ids.cpu().numpy(),ctx.gt)
      assert int(ids.min())>=0 and int(ids.max())<ctx.n
      raw.append(dict(point_id=key,config_id=p['config_id'],top_c=p['top_c'],R=p['R'],round=rnd,direction=direction,seconds=sec,recall=float(hh.mean()/10),timestamp=time.time(),gpu_uuid=exclusive(),pid=os.getpid()))
      np.savez_compressed(hp/(key+f'_{rnd}_{direction}.npz'),hits=hh);dump(rp,raw);del fn,ids
     except Exception as e:
      fail('timing',key,e);bad.add(key)
      if 'exclusive' in str(e) or 'CUDA' in str(e):raise
  return raw
 rows=[]
 for tc in TCS:
  current['staging']=tc>=512;resident={}
  if not current['staging']:resident={n:move(i,'cuda') for n,i in pool.items()}
  points=[dict(p,point_id=f'{p["config_id"].replace(" ","_")}_tc{tc}_r{p["R"]}') for p in grid(ds) if p['top_c']==tc and (p['config_id'] in quality or p['config_id'] in ['Full FP16','cuVS individual'])]
  dest=root/'curves'/f'tc{tc}';dump(root/'STATUS.json',dict(state='CURVES',top_c=tc,completed_points=len(rows),pid=os.getpid(),gpu_uuid=exclusive()))
  raw=run_group(points,dest)
  for p in points:
   name=p['config_id'];vv=[v for v in raw if v['point_id']==p['point_id']]
   if len(vv)!=10:continue
   times=[v['seconds'] for v in vv];fn=fn_for(p);torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();fn(ctx.q);torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated();del fn
   if name in quality:
    idx=get_index(name);c=next(c for c in configs if c['config_id']==name);qu,hh=cuda_quality(ctx,c,None,idx,0,ctx.q,ctx.gt,tc,p['R'],lk);np.savez_compressed(dest/(p['point_id']+'_quality.npz'),**hh);meta=quality[name]
   else:
    qu=dict(coverage=None,route_coverage=None);rb=cap if name=='cuVS individual' else sum(inventory(get_index(name)).values());meta=dict(family='native' if name=='cuVS individual' else 'FP16',degenerate=False,resident_bytes=rb,resident_mib=rb/2**20,neighbor_ratio=1. if name=='cuVS individual' else None,average_bits=8 if name=='cuVS individual' else 16)
   hitarrays=[np.load(dest/'PER_QUERY_HITS'/(p['point_id']+f'_{v["round"]}_{v["direction"]}.npz'))['hits'] for v in vv];mean_hits=np.mean(hitarrays,axis=0);duplicates=np.load(root/'CROSS_SPLIT_DUPLICATE_COUNTS.npy')>0
   row={**meta,**p,**qu};row.update(recall=float(np.mean([v['recall'] for v in vv])),qps=len(ctx.q)/float(np.median(times)),seconds=float(np.median(times)),q25=float(np.quantile(times,.25)),q75=float(np.quantile(times,.75)),query_extra_torch_peak_bytes=peak-before,query_process_torch_peak_bytes=peak,groups=10,recall_min=min(v['recall'] for v in vv),recall_max=max(v['recall'] for v in vv),nonduplicate_recall=None if duplicates.all() else float(mean_hits[~duplicates].mean()/10),nonduplicate_queries=int((~duplicates).sum()))
   rows.append(row)
  dump(root/'CURVE_RESULTS.json',rows);write_csv(root/'CURVE_RESULTS.csv',rows);resident.clear();loaded.clear();clear();print('CURVE DONE',ds,tc,len(rows),flush=True)
 sels,keys=select(rows,cap,ds);wp=root/'WINNER_LOCK.json';sel=dict(locked_at=time.time(),source_sha256=sha(root/'CURVE_RESULTS.json'),selections=sels,points=keys)
 if wp.exists():assert read(wp)['source_sha256']==sel['source_sha256'];sel=read(wp);keys=sel['points']
 else:dump(wp,sel);(root/'WINNER_LOCK.sha256').write_text(sha(wp)+'\n')
 current['staging']=True;selected=[r for r in rows if r['point_id'] in keys];dump(root/'STATUS.json',dict(state='PAIRED_RETEST',points=len(selected),pid=os.getpid(),gpu_uuid=exclusive()));run_group(selected,root/'paired')
 breakdown={}
 for name in quality:breakdown[name]=stages(get_index(name),ctx.q,tc0,r0,lk,0)
 dump(root/'STAGE_BREAKDOWN.json',breakdown);native_obj.close();loaded.clear();pool.clear();clear()
 dump(root/'COMPLETE.json',dict(status='PASS' if len(rows)==len(grid(ds)) else 'PARTIAL',points=len(rows),expected_points=len(grid(ds)),failures=fails,finished=time.time(),started=started,gpu_uuid=exclusive()))
 dump(root/'STATUS.json',dict(state='MEASUREMENTS_COMPLETE',points=len(rows),finished=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:
  dump(OUT/sys.argv[1]/('WORKER_FAILURE_'+str(time.time_ns())+'.json'),dict(time=time.time(),traceback=traceback.format_exc()));raise
