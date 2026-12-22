"""Full finite reference grids and independent fixed-index Oracle retests."""
from .common import *
from .data import Context,gpu
from .execution import *
from .history import load as historical,point_id
from baseline.stpq.fixed_cuvs_partition.native import Native
import argparse,traceback
def oracle(rows,configs,cap,targets,auto):
 selected=set();summary=[]
 for percent in [100,120]:
  feasible=[r for r in rows if r['family']=='A' and r['resident_bytes']<=cap*percent//100]
  best={t:max((r for r in feasible if r['recall']>=t),key=lambda v:v['qps'],default=None) for t in targets}
  indices=[]
  for c in configs:
   chosen={t:max((r for r in feasible if r['config_id']==c['config_id'] and r['recall']>=t),key=lambda v:v['qps'],default=None) for t in targets}
   if all(chosen.values()) and all(best.values()):
    worst=min(chosen[t]['qps']/best[t]['qps'] for t in targets)
    indices.append((worst,resident_bytes(chosen),c['dims'][0],c['dims'][1],c,chosen))
  indices.sort(key=lambda z:(-z[0],z[1],z[2],z[3]));fixed=indices[0] if indices else None
  autoc=auto[str(percent)]['selected']
  for t in targets:
   ap=max((r for r in feasible if autoc and r['config_id']==autoc['config_id'] and r['recall']>=t),key=lambda v:v['qps'],default=None)
   op=fixed[5][t] if fixed else None
   nativep=max((r for r in rows if r['config_id']=='cuVS individual' and r['recall']>=t),key=lambda v:v['qps'],default=None)
   for p in [ap,op,nativep,best[t]]:
    if p:selected.add(p['point_id'])
   summary.append(dict(budget_percent=percent,target=t,auto_config=None if autoc is None else autoc['config_id'],auto_point=None if ap is None else ap['point_id'],oracle_config=None if fixed is None else fixed[4]['config_id'],oracle_point=None if op is None else op['point_id'],cross_index_upper_point=None if best[t] is None else best[t]['point_id'],native_point=None if nativep is None else nativep['point_id'],oracle_maximin_score=None if fixed is None else fixed[0],status='AUTO_REJECT' if autoc is None else 'AUTO_UNREACHABLE' if ap is None else 'REFERENCE_UNREACHABLE' if op is None else 'READY'))
  for c in ([autoc] if autoc else [])+([fixed[4]] if fixed else []):
   selected.update(r['point_id'] for r in rows if r['config_id']==c['config_id'] and r['top_c']==64 and r['R']==128)
 return summary,selected
def resident_bytes(chosen):return next(iter(chosen.values()))['resident_bytes']
@torch.no_grad()
def main():
 a=argparse.ArgumentParser();a.add_argument('--dataset',required=True);args=a.parse_args();ds=args.dataset;configure();approval();lock();uuid=exclusive()
 assert read(OUT/'SMOKE_TEST.json')['status']=='PASS'
 root=OUT/ds;root.mkdir(exist_ok=True);started=time.time();aff=root/'FORMAL_AFFINITY.json'
 if aff.exists():assert read(aff)['gpu_uuid']==uuid,'Resume this comparison on its original GPU'
 else:dump(aff,dict(gpu_uuid=uuid,first_start=started))
 ctx=Context(ds);ctx.test();auto=read(root/'selection/SELECTION_LOCK.json')['decisions'];configs={config(c['dims'])['config_id']:config(c['dims']) for c in lock()['references'][ds]}
 for v in auto.values():
  if v['selected']:c=v['selected'];configs[c['config_id']]=config(c['dims'])
 configs=list(configs.values());configs.sort(key=lambda c:c['dims']);cap=ctx.meta['cap_bytes'];known=historical(ds,configs)
 if (root/'CURVE_RESULTS.json').exists():
  saved=read(root/'CURVE_RESULTS.json')
  invalid=[r for r in saved if r.get('family')=='A' and (r.get('bits')!=[16,8,4] or r['resident_bytes']!=resident(ctx.meta,r['dims']) or 'code0' in r.get('inventory',r.get('resident_inventory',{})))]
  if invalid:dump(root/('INVALID_REUSE_'+str(time.time_ns())+'.json'),dict(reason='Historical template identity mismatch; preserved, not reused',rows=invalid))
  bad={r['point_id'] for r in invalid};known.update({r['point_id']:r for r in saved if r['point_id'] not in bad})
 expected=[dict(config_id=c['config_id'],top_c=tc,R=r,local_k=LK[ds],point_id=point_id(c['config_id'],tc,r)) for c in configs for tc in TCS for r in RS[ds] if tc*LK[ds]>=r]
 expected += [dict(config_id=n,top_c=tc,R=0,local_k=0,point_id=point_id(n,tc,0)) for n in ['cuVS individual','Full FP16'] for tc in TCS]
 dump(root/'EVALUATION_GRID_LOCK.json',dict(time=time.time(),configs=configs,points=expected,selection_sha256=sha(OUT/'ALL_SELECTIONS_LOCK.json'),expected_points=len(expected),historical_available=len(known)))
 pool={};meta={};fails=[];loaded={}
 def failure(phase,key,e):
  fails.append(dict(phase=phase,key=key,error=repr(e),traceback=traceback.format_exc(),time=time.time()));dump(root/'FAILURES.json',fails);print('FAIL',ds,phase,key,repr(e),flush=True)
 def get(name):
  if loaded.get('name')!=name:
   loaded.clear();clear()
   if name not in pool:
    if name=='Full FP16':idx=full_index(ctx);meta[name]=dict(resident_bytes=sum(inventory(idx).values()),family='FP16',average_bits=16)
    else:
     c=next(c for c in configs if c['config_id']==name);rep,idx,sec=build(ctx,c)
     qpath=root/'quality'/name/'RESULT.json'
     if qpath.exists():m=read(qpath);assert m['pstar_sha256']==rep['pstar_sha256']
     else:
      m=dict(**c,**metrics(ctx,rep,ctx.q,ctx.pairs),resident_bytes=sum(inventory(idx).values()),resident_mib=sum(inventory(idx).values())/2**20,build_s=sec,pstar_sha256=rep['pstar_sha256'],backend=idx['backend'],mode=idx['p5_mode'],inventory=inventory(idx));dump(qpath,m)
     meta[name]=m;del rep
    pool[name]=move(idx,'cpu');del idx;clear()
   loaded.update(name=name,index=move(pool[name],'cuda'))
  return loaded['index']
 # A baseline is constructed in this process for each final paired comparison.
 native_obj=Native(ctx.x[ctx.mapping],len(ctx.c),False,ctx.c,ctx.lenc.to(torch.uint32));iv=native_obj.inventory()
 actualcap=sum(r['bytes'] for r in iv if r['kind']=='index')+ctx.mapping.numel()*8+ctx.zeros.numel()*8
 assert actualcap==cap,(actualcap,cap)
 dump(root/'NATIVE_STORAGE_AUDIT.json',dict(resident_bytes=cap,inventory=iv))
 def function(p):
  name=p['config_id'];tc=p['top_c'];r=p['R']
  if name=='cuVS individual':
   def f(q):
    ids,dist,_=native_obj.search(q,tc)
    scores=1-dist*.5 if len(ctx.zeros) else -dist
    return ours.merge_zero(ids,scores,ctx.mapping,ctx.zeros,q)
   return f
  idx=get(name)
  return (lambda q:full_query(idx,q,tc)) if name=='Full FP16' else (lambda q:query(idx,q,tc,r,LK[ds])[0])
 def group(points,path):
  path.mkdir(parents=True,exist_ok=True);rawpath=path/'RAW.json';raw=read(rawpath) if rawpath.exists() else [];done={(v['round'],v['direction'],v['point_id']) for v in raw};bad=set()
  for rnd in range(5):
   for direction,order in [('forward',points),('reverse',points[::-1])]:
    for p in order:
     key=p['point_id']
     if (rnd,direction,key) in done or key in bad:continue
     try:
      exclusive();fn=function(p)
      for _ in range(2):fn(ctx.q)
      t=sync_time()
      for _ in range(3):ids=fn(ctx.q)
      sec=(sync_time()-t)/3;exclusive();got=ids.cpu().numpy();assert got.min()>=0 and got.max()<ctx.n
      hh=hit_counts(got,ctx.gt);raw.append(dict(**p,round=rnd,direction=direction,seconds=sec,recall=float(hh.mean()/10),gpu_uuid=uuid,time=time.time()))
      dest=path/'PER_QUERY_HITS';dest.mkdir(exist_ok=True);np.savez_compressed(dest/(key+f'_{rnd}_{direction}.npz'),hits=hh)
      dump(rawpath,raw);del fn,ids
     except Exception as e:
      failure('timing',key,e);bad.add(key)
      if 'exclusive' in str(e) or 'CUDA' in str(e):raise
  return raw
 for tc in TCS:
  points=[p for p in expected if p['top_c']==tc and p['point_id'] not in known]
  if not points:continue
  dump(root/'STATUS.json',dict(state='CURVES',top_c=tc,pid=os.getpid(),gpu_uuid=uuid,missing_points=len(points)))
  raw=group(points,root/'curves'/f'tc{tc}')
  for p in points:
   vals=[v for v in raw if v['point_id']==p['point_id']]
   if len(vals)!=10:continue
   name=p['config_id'];secs=[v['seconds'] for v in vals]
   if name not in ['cuVS individual','Full FP16']:
    idx=get(name);qu,hits=coverage(ctx,idx,ctx.q,ctx.gt,tc,p['R'],LK[ds]);m=meta[name]
    np.savez_compressed(root/'curves'/f'tc{tc}'/(p['point_id']+'_coverage.npz'),**hits)
   else:qu={};m=meta[name] if name=='Full FP16' else dict(resident_bytes=cap,family='native',average_bits=8)
   fn=function(p);torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();fn(ctx.q);torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()-before;del fn
   row={**m,**p,**qu};row.update(source='measured',recall=float(np.mean([v['recall'] for v in vals])),qps=len(ctx.q)/float(np.median(secs)),seconds=float(np.median(secs)),q25=float(np.quantile(secs,.25)),q75=float(np.quantile(secs,.75)),query_extra_torch_peak_bytes=peak,groups=10)
   known[p['point_id']]=row
  dump(root/'CURVE_RESULTS.json',list(known.values()));csv_write(root/'CURVE_RESULTS.csv',list(known.values()));print('CURVE',ds,tc,len(known),flush=True)
 rows=[known[p['point_id']] for p in expected if p['point_id'] in known]
 # Formal Oracle reference includes new automatic cuts and all locked references.
 summary,keys=oracle(rows,configs,cap,TARGETS[ds],auto)
 wp=root/'WINNER_LOCK.json'
 if wp.exists():assert read(wp)['curve_hash']==ah(np.frombuffer(json.dumps(rows,sort_keys=True).encode(),dtype=np.uint8))
 else:
  dump(wp,dict(time=time.time(),curve_hash=ah(np.frombuffer(json.dumps(rows,sort_keys=True).encode(),dtype=np.uint8)),comparisons=summary,points=sorted(keys),grid_complete=len(rows)==len(expected)))
  wp.with_suffix('.sha256').write_text(sha(wp)+'\n')
 selected=[r for r in rows if r['point_id'] in keys];dump(root/'STATUS.json',dict(state='PAIRED_RETEST',points=len(selected),pid=os.getpid(),gpu_uuid=uuid))
 # Keep point metadata small and JSON-native for raw timing records.
 points=[{k:r[k] for k in ['config_id','top_c','R','local_k','point_id']} for r in selected]
 group(points,root/'paired')
 breakdown={};path_audit={}
 for v in auto.values():
  c=v['selected']
  if c is None or c['config_id'] in breakdown:continue
  idx=get(c['config_id']);samples=[]
  for _ in range(10):_,_,ex=query(idx,ctx.q,64,128,LK[ds],diagnose=True);samples.append(ex['ms'])
  breakdown[c['config_id']]=samples
  # Manual and auto use the identical already-built index and function;
  # this is equality verification, not two independent timing samples.
  a=query(idx,ctx.q,64,128,LK[ds])[0];b=query(idx,ctx.q,64,128,LK[ds])[0]
  path_audit[c['config_id']]=dict(ids_equal=bool(torch.equal(a,b)),shared_query_function=True,backend=idx['backend'],mode=idx['p5_mode'],resident_actual=sum(inventory(idx).values()),resident_model=resident(ctx.meta,c['dims']))
 dump(root/'STAGE_BREAKDOWN.json',breakdown);dump(root/'QUERY_PATH_AUDIT.json',path_audit)
 dump(root/'CURVE_RESULTS.json',rows);csv_write(root/'CURVE_RESULTS.csv',rows)
 native_obj.close();loaded.clear();pool.clear();clear()
 dump(root/'COMPLETE.json',dict(status='PASS' if len(rows)==len(expected) and not fails else 'PARTIAL',points=len(rows),expected=len(expected),failures=fails,started=started,finished=time.time(),gpu_uuid=uuid))
 dump(root/'STATUS.json',dict(state='MEASUREMENTS_COMPLETE',finished=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:
  args=argparse.ArgumentParser();args.add_argument('--dataset',required=True);a=args.parse_args();dump(OUT/a.dataset/('WORKER_FAILURE_'+str(time.time_ns())+'.json'),dict(time=time.time(),traceback=traceback.format_exc()));raise
