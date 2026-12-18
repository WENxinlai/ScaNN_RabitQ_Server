"""Formal test evaluation only after immutable base-only selection locks exist."""
import gc,time,sys
import torch
from .common import *
from .data import Context,gpu,inventory
from .evaluate import Scanner,metrics,native,native_rmse,hit_counts
from .api import search
from .bench import exclusive

@torch.no_grad()
def run(ds):
 configure();lock();exclusive();dest=OUT/'p1_3'/ds;
 if (dest/'COMPLETE_ORACLE.json').exists():
  import shutil
  archived_dir=dest/'generic_oracle_reference';archived_dir.mkdir(exist_ok=True)
  for name in ['oracle','ORACLE_RESULTS.csv','ORACLE_RESULTS.json','ORACLE_TIMING_RAW.json','ORACLE_PER_QUERY_HITS.npz','COMPLETE_ORACLE.json','FORMAL_REFERENCE.json']:
   p=dest/name
   if p.exists():
    assert not (archived_dir/name).exists();shutil.move(str(p),str(archived_dir/name))
 selection=read(dest/'SELECTION_LOCK.json');selection_sha=sha(dest/'SELECTION_LOCK.json');assert selection_sha==(dest/'SELECTION_LOCK.sha256').read_text().strip()
 candidates=read(dest/'CANDIDATE_LOCK.json')['oracle'];ctx=Context(ds);ctx.test();tc,r,lk=BUDGET[ds];est,cap,inv=native(ctx);native_error=native_rmse(ctx,est,ctx.q,ctx.pairs['gt']);del est;gc.collect();torch.cuda.empty_cache()
 scanner=Scanner(ctx,ctx.q);fpids=scanner.reference();fp16=float(hit_counts(fpids,ctx.gt).mean()/10);dump(dest/'FORMAL_REFERENCE.json',dict(fp16_recall=fp16,native_rmse=native_error,cap_bytes=cap,selection_sha256=selection_sha,test_read_after_selection=True))
 rows=[];cpu_indexes={};modes={};hits={}
 for c in candidates:
  name=c['shape_id'];folder=dest/'oracle'/name;folder.mkdir(parents=True,exist_ok=True);print('ORACLE',ds,name,flush=True)
  rep=ctx.materialize(c);cal=read(dest/'candidates'/name/'RESULT.json');mode=cal['mode'];backend='packed'
  if ds in FROZEN and c['bits']==FROZEN[ds][0] and c['dims']==FROZEN[ds][1]:
   backend='production_b' if c['bits'][0]!=16 else 'production_a';mode=2 if ds=='GIST' else 0
  idx=ctx.index(c,rep,mode,backend)
  out,_,e=search(idx,ctx.q,tc,r,lk,mode,details=True);ci=e['candidates'].long();orig=ctx.mapping[ctx.order[ci.clamp_min(0)]];orig.masked_fill_(ci<0,-1);hh=hit_counts(out.cpu().numpy(),ctx.gt);hits[name]=hh
  met=metrics(ctx,rep,ctx.q,ctx.pairs);row=dict(**c,**met,mode=mode,backend=backend,recall=float(hh.mean()/10),coverage=float(hit_counts(orig.cpu().numpy(),ctx.gt).mean()/10),fp16_recall=fp16,recall_loss_pp=(fp16-float(hh.mean()/10))*100,neighbor_ratio=met['neighbor_rmse']/native_error,resident_mib=sum(inventory(idx).values())/2**20,quality_pass=float(hh.mean()/10)>=fp16-.002-1e-12 and met['neighbor_rmse']<=native_error and sum(inventory(idx).values())<=cap)
  dump(folder/'QUALITY.json',row);rows.append(row);modes[name]=mode
  # CPU staging is outside the timed GPU-resident query window. Shared metadata is retained once.
  cpu_indexes[name]={k:(v.cpu() if isinstance(v,torch.Tensor) and k not in ['centers','center_norms','p','offsets','originals','mapping','zeros'] else v.cpu() if isinstance(v,torch.Tensor) else v) for k,v in idx.items()}
  del rep,idx,out,e,ci,orig;gc.collect();torch.cuda.empty_cache()
 np.savez_compressed(dest/'ORACLE_PER_QUERY_HITS.npz',**hits)
 names=list(cpu_indexes);raw=[];rawpath=dest/'ORACLE_TIMING_RAW.json'
 if rawpath.exists():raw=read(rawpath)
 done={(x['round'],x['direction'],x['config_id']) for x in raw}
 for rnd in range(5):
  for direction,order in [('forward',names),('reverse',names[::-1])]:
   for name in order:
    if (rnd,direction,name) in done:continue
    exclusive();idx={k:(v.cuda() if isinstance(v,torch.Tensor) else v) for k,v in cpu_indexes[name].items()}
    # Two-segment scale_mid aliases scale0 in resident accounting.
    if idx['mid'].shape[1]==0:idx['scale_mid']=idx['scale0']
    for _ in range(2):search(idx,ctx.q,tc,r,lk,modes[name])
    st=sync_time()
    for _ in range(3):search(idx,ctx.q,tc,r,lk,modes[name])
    sec=(sync_time()-st)/3;raw.append(dict(config_id=name,round=rnd,direction=direction,seconds=sec,gpu_uuid=exclusive()));dump(rawpath,raw);del idx;gc.collect();torch.cuda.empty_cache()
 for row in rows:
  v=np.array([z['seconds'] for z in raw if z['config_id']==row['config_id']]);row.update(qps=len(ctx.q)/float(np.median(v)),seconds=float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75)))
 write_csv(dest/'ORACLE_RESULTS.csv',rows);dump(dest/'ORACLE_RESULTS.json',rows);dump(dest/'COMPLETE_ORACLE.json',dict(status='PASS',points=len(rows),selection_sha256=selection_sha,finished=time.time()))
if __name__=='__main__':run(sys.argv[1])
