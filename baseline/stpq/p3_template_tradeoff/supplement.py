"""Separately locked external-data curves; same-card interleaving."""
from .engine import *
from .run import move
from .bench import stages
from .smoke import main as smoke
from baseline.stpq.fixed_cuvs_partition.native import Native
import sys,traceback

@torch.no_grad()
def main():
 configure();spec=lock();ds=spec['dataset'];exclusive();smoke()
 ctx=Context(ds);ctx.test();tc0,r0,lk=BUDGET[ds]
 est,cap,inv=native(ctx);nr=native_rmse(ctx,est,ctx.q,ctx.pairs['gt']);del est;clear()
 dump(OUT/'NATIVE_ERROR_REFERENCE.json',dict(neighbor_rmse=nr,resident_bytes=cap,inventory=inv))
 fp,_=full_index(ctx);fph=hit_counts(full_search(fp,ctx.q,tc0).cpu().numpy(),ctx.gt);fpref=float(fph.mean()/10)
 pool={'Full FP16':move(fp,'cpu')};del fp;clear();quality={};memory=[];scanner=Scanner(ctx,ctx.q)
 for c in spec['configs']:
  name=c['config_id'];print('SUPPLEMENT BUILD',ds,name,flush=True)
  rep=ctx.materialize(c);idx=ctx.index(c,rep,0,'packed');met=metrics(ctx,rep,ctx.q,ctx.pairs)
  qu,hh=cuda_quality(ctx,c,rep,idx,0,ctx.q,ctx.gt,tc0,r0,lk)
  _,oi=scanner.scan(rep['head'],(ctx.q@rep['p'][:,:c['stage1_dim']]).half(),rep['bh'])
  oh=hit_counts(scanner.rerank(rep,oi),ctx.gt)
  inventory_bytes=inventory(idx);rb=sum(inventory_bytes.values())
  quality[name]=dict(**c,**met,**qu,resident_bytes=rb,resident_mib=rb/2**20,neighbor_ratio=met['neighbor_rmse']/nr,
   resident_ratio=rb/cap,fp16_recall=fpref,loss_pp=(fpref-qu['recall'])*100,
   offline_recall=float(oh.mean()/10),cuda_minus_offline_pp=(qu['recall']-float(oh.mean()/10))*100,
   old_quality_pass=c['average_bits']<=8 and rb<=cap and qu['recall']>=fpref-.002 and met['neighbor_rmse']<=nr,
   relaxed_payload_quality_pass=rb<=cap and qu['recall']>=fpref-.002 and met['neighbor_rmse']<=nr,
   pstar_sha256=rep['pstar_sha256'],orthogonality=rep['orthogonality'],mode=0,backend='experimental_generic')
  folder=OUT/'quality'/name;folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'PER_QUERY_HITS.npz',**hh,offline_hits=oh,fp16=fph)
  for k,v in inventory_bytes.items():memory.append(dict(config_id=name,tensor=k,bytes=v))
  pool[name]=move(idx,'cpu');del idx,rep;clear();dump(OUT/'QUALITY.json',quality)
 del scanner;clear();write_csv(OUT/'MEMORY_BREAKDOWN.csv',memory)
 obj=Native(ctx.x[ctx.mapping],len(ctx.c),False,ctx.c,ctx.lenc.to(torch.uint32));rows=[];st=[]
 for tc in spec['top_c']:
  path=OUT/'curves'/f'tc{tc}';path.mkdir(parents=True,exist_ok=True);rp=path/'RAW.json';raw=read(rp) if rp.exists() else []
  done={(r['round'],r['direction'],r['point_id']) for r in raw};points=[r for r in spec['grid'] if r['top_c']==tc]
  for rnd in range(5):
   for direction,order in [('forward',points),('reverse',points[::-1])]:
    for p in order:
     name=p['config_id'];key=name.replace(' ','_')+f'_tc{tc}_r{p["R"]}'
     if (rnd,direction,key) in done:continue
     exclusive();idx=None if name=='cuVS individual' else move(pool[name],'cuda')
     if name=='cuVS individual':
      def fn():
       ids,dist,_=obj.search(ctx.q,tc);return ours.merge_zero(ids,-dist,ctx.mapping,ctx.zeros,ctx.q)
     elif name=='Full FP16':fn=lambda:full_search(idx,ctx.q,tc)
     else:fn=lambda:search(idx,ctx.q,tc,p['R'],lk,0)[0]
     for _ in range(2):fn()
     t=sync_time()
     for _ in range(3):ids=fn()
     seconds=(sync_time()-t)/3;exclusive();hh=hit_counts(ids.cpu().numpy(),ctx.gt)
     raw.append(dict(**p,point_id=key,round=rnd,direction=direction,seconds=seconds,recall=float(hh.mean()/10),timestamp=time.time(),gpu_uuid=exclusive()))
     dump(rp,raw);hp=path/'PER_QUERY_HITS';hp.mkdir(exist_ok=True);np.savez_compressed(hp/(key+f'_{rnd}_{direction}.npz'),hits=hh)
     if rnd==0 and direction=='forward' and name in quality and tc==tc0 and p['R']==r0:st.append(dict(config_id=name,**stages(idx,ctx.q,tc,p['R'],lk,0)))
     del idx,fn,ids;clear()
  for p in points:
   name=p['config_id'];v=[x for x in raw if x['config_id']==name and x['R']==p['R']];ts=[x['seconds'] for x in v]
   assert len(ts)==10
   meta=quality.get(name,dict(family='native' if name=='cuVS individual' else 'FP16',resident_bytes=cap if name=='cuVS individual' else sum(inventory(pool[name]).values())))
   row={**meta,**p};row.update(recall=v[0]['recall'],recall_min=min(x['recall'] for x in v),recall_max=max(x['recall'] for x in v),qps=len(ctx.q)/float(np.median(ts)),seconds=float(np.median(ts)),q25=float(np.quantile(ts,.25)),q75=float(np.quantile(ts,.75)),groups=10)
   row['resident_mib']=row['resident_bytes']/2**20;rows.append(row)
  dump(OUT/'CURVE_RESULTS.json',rows);write_csv(OUT/'CURVE_RESULTS.csv',rows);print('SUPPLEMENT CURVE',ds,tc,len(rows),flush=True)
 obj.close();dump(OUT/'STAGE_BREAKDOWN.json',st)
 dump(OUT/'COMPLETE.json',dict(status='PASS',points=len(rows),expected=spec['points'],finished=time.time(),gpu_uuid=exclusive()))

if __name__=='__main__':
 try:main()
 except Exception:dump(OUT/'WORKER_FAILURE.json',dict(time=time.time(),traceback=traceback.format_exc()));raise
