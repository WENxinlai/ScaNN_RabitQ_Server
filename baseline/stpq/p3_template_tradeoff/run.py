"""Complete LAION curves, locked winner union and independent paired retest."""
from .engine import *
from .protocol import CONFIGS,TARGETS,CAPS
from .bench import stages
from .evaluate import paired_ci
from baseline.stpq.fixed_cuvs_partition.native import Native
import traceback

def move(idx,device):
 memo={};out={}
 for k,v in idx.items():
  if isinstance(v,torch.Tensor):
   key=id(v)
   if key not in memo:memo[key]=v.to(device)
   out[k]=memo[key]
  else:out[k]=v
 return out

def choose(rows,cap):
 records=[];chosen=set()
 families={'A':lambda r:r['family']=='A','A_nonempty':lambda r:r['family']=='A' and not r['degenerate'],
  'A+L/D':lambda r:r['family'] in ['A','L','D'],'A+B3':lambda r:r['family'] in ['A','B'],
  'all':lambda r:r['family'] in ['A','B','L','D'],'B3':lambda r:r['config_id']=='B3'}
 for factor in CAPS:
  for target in TARGETS:
   for name,accept in families.items():
    good=[r for r in rows if accept(r) and r['resident_bytes']<=cap*factor and r['recall']>=target]
    best=max(good,key=lambda r:(r['qps'],-r['resident_bytes'],r['point_id'])) if good else None
    records.append(dict(memory_cap_factor=factor,target=target,family=name,
     point_id=None if best is None else best['point_id'],status='INFEASIBLE' if best is None else 'SELECTED'))
    if best:chosen.add(best['point_id'])
 for target in TARGETS:
  good=[r for r in rows if r['config_id']=='cuVS individual' and r['recall']>=target]
  best=max(good,key=lambda r:r['qps']) if good else None
  records.append(dict(memory_cap_factor=None,target=target,family='cuVS external',point_id=None if best is None else best['point_id'],status='INFEASIBLE' if best is None else 'SELECTED'))
  if best:chosen.add(best['point_id'])
 return records,sorted(chosen)

@torch.no_grad()
def main():
 configure();lock();exclusive()
 assert read(OUT/'SMOKE.json')['status']=='PASS'
 started=time.time();dump(OUT/'STATUS.json',dict(state='BUILDING',pid=os.getpid(),gpu_uuid=exclusive(),started=started))
 ctx=Context('LAION');ctx.test()
 expected=lock()['inputs']
 for key in ['base_sha256','query_sha256','gt_sha256','centers_sha256','labels_sha256','pca_sha256','pair_hashes']:
  assert ctx.hashes[key]==expected[key],key
 ctx.meta['cap_bytes']=int(ctx.meta['cap_bytes'])
 est,cap,inv=native(ctx);nr=native_rmse(ctx,est,ctx.q,ctx.pairs['gt']);del est;clear()
 dump(OUT/'NATIVE_ERROR_REFERENCE.json',dict(neighbor_rmse=nr,resident_bytes=cap,inventory=inv))
 full,_=full_index(ctx);full_cpu=move(full,'cpu');del full;clear()
 pool={};quality={};memory=[];failures=[]
 scanner=Scanner(ctx,ctx.q)
 for c in CONFIGS:
  name=c['config_id'];dest=OUT/'quality'/name;dest.mkdir(parents=True,exist_ok=True)
  print('BUILD',name,flush=True)
  try:
   rep=ctx.materialize(c);idx=ctx.index(c,rep,0,'production_b' if name=='B3' else 'packed')
   inventory_bytes=inventory(idx);rb=sum(inventory_bytes.values())
   for key,nb in inventory_bytes.items():memory.append(dict(config_id=name,tensor=key,bytes=nb))
   if (dest/'RESULT.json').exists():
    record=read(dest/'RESULT.json');assert record['pstar_sha256']==rep['pstar_sha256'] and record['resident_bytes']==rb
   else:
    met=metrics(ctx,rep,ctx.q,ctx.pairs);qu,hits=cuda_quality(ctx,c,rep,idx,0,ctx.q,ctx.gt,32,256,32)
    ss,ii=scanner.scan(rep['head'],(ctx.q@rep['p'][:,:c['stage1_dim']]).half(),rep['bh'])
    offline=scanner.rerank(rep,ii);oh=hit_counts(offline,ctx.gt);oc=hit_counts(ii,ctx.gt)
    np.savez_compressed(dest/'PER_QUERY_HITS.npz',**hits,offline_hits=oh,offline_coverage=oc)
    record=dict(**c,**met,**qu,resident_bytes=rb,resident_mib=rb/2**20,resident_ratio=rb/cap,
     neighbor_ratio=met['neighbor_rmse']/nr,backend=idx['backend'],mode=0,
     pstar_sha256=rep['pstar_sha256'],orthogonality=rep['orthogonality'],inventory=inventory_bytes,
     offline_recall=float(oh.mean()/10),offline_coverage=float(oc.mean()/10),
     cuda_minus_offline_pp=(qu['recall']-float(oh.mean()/10))*100,
     E1=float(ctx.ev[:c['stage1_dim']].sum()/ctx.ev.sum()),build_s=rep['build_s'])
    dump(dest/'RESULT.json',record)
   quality[name]=record;pool[name]=move(idx,'cpu');del idx,rep;clear()
   print('BUILT',name,record['recall'],record['resident_mib'],flush=True)
  except Exception as e:
   failures.append(dict(config_id=name,phase='build_quality',error=repr(e),traceback=traceback.format_exc(),time=time.time()))
   dump(OUT/'FAILURES.json',failures);print(traceback.format_exc(),flush=True)
   if isinstance(e,torch.cuda.OutOfMemoryError):clear()
 write_csv(OUT/'MEMORY_BREAKDOWN.csv',memory);dump(OUT/'QUALITY.json',quality)
 del scanner;clear()
 native_obj=Native(ctx.x[ctx.mapping],len(ctx.c),False,ctx.c,ctx.lenc.to(torch.uint32))
 native_inv=native_obj.inventory();native_cap=sum(x['bytes'] for x in native_inv if x['kind']=='index')+ctx.mapping.numel()*8+ctx.zeros.numel()*8
 assert native_cap==cap
 pool['Full FP16']=full_cpu
 def native_fn(q):
  ids,dist,_=native_obj.search(q,current['tc']);return ours.merge_zero(ids,-dist,ctx.mapping,ctx.zeros,q)
 current={};loaded={}
 def get_index(name):
  if current.get('staging',False):
   if loaded.get('name')!=name:
    loaded.clear();clear();loaded.update(name=name,index=move(pool[name],'cuda'))
   return loaded['index']
  return resident[name]
 # Materialize per-slot outside warmup/timer when wide route workspaces need room.
 def fn_for(name,tc,r):
  if name=='cuVS individual':return lambda q:native_fn(q)
  idx=get_index(name)
  return (lambda q:full_search(idx,q,tc)) if name=='Full FP16' else (lambda q:search(idx,q,tc,r,32,0)[0])
 def run_group(points,dest,independent=False):
  dest.mkdir(parents=True,exist_ok=True);rawpath=dest/'RAW.json';raw=read(rawpath) if rawpath.exists() else []
  done={(v['round'],v['direction'],v['point_id']) for v in raw}
  for rnd in range(5):
   for direction,order in [('forward',points),('reverse',points[::-1])]:
    for point in order:
     key=point['point_id'];name=point['config_id'];tc=point['top_c'];r=point['R']
     if (rnd,direction,key) in done:continue
     exclusive();current['tc']=tc;fn=fn_for(name,tc,r)
     for _ in range(2):fn(ctx.q)
     t=sync_time()
     for _ in range(3):ids=fn(ctx.q)
     seconds=(sync_time()-t)/3;exclusive()
     hh=hit_counts(ids.cpu().numpy(),ctx.gt)
     assert ids.min()>=0 and ids.max()<ctx.n
     row=dict(point_id=key,config_id=name,top_c=tc,R=r,round=rnd,direction=direction,seconds=seconds,
      recall=float(hh.mean()/10),timestamp=time.time(),gpu_uuid=exclusive(),pid=os.getpid())
     raw.append(row);dump(rawpath,raw)
     hp=dest/'PER_QUERY_HITS';hp.mkdir(exist_ok=True)
     np.savez_compressed(hp/(key+f'_{rnd}_{direction}.npz'),hits=hh)
     del fn,ids
  return raw
 rows=[]
 for tc in TCS:
  current['staging']=tc>=512;resident={}
  if not current['staging']:resident={name:move(idx,'cuda') for name,idx in pool.items()}
  points=[dict(config_id=name,top_c=tc,R=r,point_id=f'{name.replace(" ","_")}_tc{tc}_r{r}') for name in quality for r in [128,256] if tc*32>=r]
  points += [dict(config_id=name,top_c=tc,R=0,point_id=f'{name.replace(" ","_")}_tc{tc}_r0') for name in ['Full FP16','cuVS individual']]
  dump(OUT/'STATUS.json',dict(state='CURVES',top_c=tc,completed_points=len(rows),pid=os.getpid(),gpu_uuid=exclusive()))
  raw=run_group(points,OUT/'curves'/f'tc{tc}')
  for p in points:
   name=p['config_id'];vv=[v for v in raw if v['point_id']==p['point_id']];times=[v['seconds'] for v in vv]
   current['tc']=tc;fn=fn_for(name,tc,p['R']);torch.cuda.synchronize();base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
   fn(ctx.q);torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated();del fn
   if name in quality:
    idx=get_index(name);c=next(c for c in CONFIGS if c['config_id']==name)
    qu,hh=cuda_quality(ctx,c,None,idx,0,ctx.q,ctx.gt,tc,p['R'],32)
    np.savez_compressed(OUT/'curves'/f'tc{tc}'/(p['point_id']+'_quality.npz'),**hh)
    meta=quality[name]
   else:
    qu=dict(recall=vv[0]['recall'],coverage=None,route_coverage=None)
    rb=cap if name=='cuVS individual' else sum(inventory(get_index(name)).values())
    meta=dict(family='native' if name=='cuVS individual' else 'FP16',degenerate=False,resident_bytes=rb,
     resident_mib=rb/2**20,neighbor_ratio=1. if name=='cuVS individual' else None,average_bits=8 if name=='cuVS individual' else 16)
   row={**meta,**p};row.update(qu,qps=len(ctx.q)/float(np.median(times)),seconds=float(np.median(times)),
    q25=float(np.quantile(times,.25)),q75=float(np.quantile(times,.75)),query_extra_torch_peak_bytes=peak-base,
    query_process_torch_peak_bytes=peak,groups=len(vv),recall_min=min(v['recall'] for v in vv),recall_max=max(v['recall'] for v in vv))
   rows.append(row)
  dump(OUT/'CURVE_RESULTS.json',rows);write_csv(OUT/'CURVE_RESULTS.csv',rows)
  resident.clear();loaded.clear();clear();print('CURVE DONE',tc,len(rows),flush=True)
 # Freeze the winner union before starting a completely independent measurement.
 selections,keys=choose(rows,cap);sel=dict(locked_at=time.time(),source_sha256=sha(OUT/'CURVE_RESULTS.json'),selections=selections,points=keys)
 sp=OUT/'WINNER_LOCK.json'
 if sp.exists():assert read(sp)['source_sha256']==sel['source_sha256'];sel=read(sp);keys=sel['points']
 else:dump(sp,sel);(OUT/'WINNER_LOCK.sha256').write_text(sha(sp)+'\n')
 write_csv(OUT/'TARGET_SELECTIONS.csv',sel['selections'])
 current['staging']=True;selected=[r for r in rows if r['point_id'] in keys]
 dump(OUT/'STATUS.json',dict(state='PAIRED_RETEST',points=len(selected),pid=os.getpid(),gpu_uuid=exclusive()))
 run_group(selected,OUT/'paired',True)
 # Main-point stage events are separate from formal wall-clock.
 breakdown={}
 for name in quality:
  idx=get_index(name);breakdown[name]=stages(idx,ctx.q,32,256,32,0)
 dump(OUT/'STAGE_BREAKDOWN.json',breakdown)
 native_obj.close();loaded.clear();pool.clear();clear()
 dump(OUT/'COMPLETE.json',dict(status='PASS' if len(rows)==601 else 'PARTIAL',points=len(rows),failures=failures,
  finished=time.time(),started=started,gpu_uuid=exclusive()))
 dump(OUT/'STATUS.json',dict(state='MEASUREMENTS_COMPLETE',points=len(rows),finished=time.time()))

if __name__=='__main__':
 try:main()
 except Exception:
  dump(OUT/'WORKER_FAILURE.json',dict(time=time.time(),traceback=traceback.format_exc()));raise
