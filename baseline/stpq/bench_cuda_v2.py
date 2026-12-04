"""Confirmed, serial v2 numerical gates and complete GPU-resident measurements."""
import sys,json,csv,time,os,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'baseline/stpq';sys.path[:0]=[str(ROOT),str(HERE)]
import numpy as np
import torch
import cuda_v2 as v2
import decoupled as v1
import baselines_cuda as controls
from build_decoupled import data,build,resident,CONFIG
from decoupled_v2 import normalized
from decoupled_feasibility import coverage,csv_write,select
from bench_decoupled import timing
from offline_feasibility import dump,sha
OUT=ROOT/'V100/stpq/cuda_v2';CACHE=ROOT/'.cache/stpq/cuda_v2';TCS=[16,24,32,48,64,96,128]

def load_data(ds):
 if ds!='LAION':return data(ds)
 raw=np.load(ROOT/'LAION/img_emb_0.npy',mmap_mode='r');z=np.load(CACHE/'LAION_partition.npz')
 return normalized(raw[:990448]),normalized(raw[990448:]),np.load(CACHE/'LAION_gt.npy'),z['centers'],z['labels'],json.loads((CACHE/'LAION_manifest.json').read_text())

def configs(ds):
 r=CONFIG[ds][1];result=[('fp16',0,0),('rabitq',0,0)]
 if ds=='GIST':result.append(('fp16_tiled',0,0))
 result += [('v1',lk,r) for lk in (16,32,r)]
 pairs=[(lk,rr) for lk in (12,16) for rr in (64,96,128)] if ds=='SIFT' else [(lk,r) for lk in (16,32,r)]
 result += [(mode,lk,rr) for mode in ('unfused','v2') for lk,rr in pairs]
 return result

def name(cfg):
 m,lk,r=cfg;return m if not lk else f'{m}_l{lk}_r{r}'

def mark(out,state,**kw):
 dump(out/'PROGRESS.json',dict(state=state,pid=os.getpid(),**kw));print(state,kw,flush=True)

@torch.no_grad()
def run(ds):
 out=OUT/ds;out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 production={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('scann_indexing.py','gemini_quantize.py','integration_copy.py')}
 mark(out,'loading');xn,qn,gt,cn,ln,manifest=load_data(ds)
 x,q,c=[torch.from_numpy(np.array(z,copy=True)).cuda() for z in (xn,qn,cn)];labels=torch.from_numpy(np.asarray(ln,dtype=np.int64)).cuda()
 v2.extension();v1.extension()
 manifest.update(base_sha256=sha(xn),query_sha256=sha(qn),gt_sha256=sha(gt),production_sha256=production,gpu=torch.cuda.get_device_name(),gpu_id=os.getenv('CUDA_VISIBLE_DEVICES'))
 dump(out/'MANIFEST.json',manifest)
 if ds=='LAION':
  idx,prep=build(x,c,labels,256);CACHE.mkdir(parents=True,exist_ok=True)
  torch.save({k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in idx.items()},CACHE/'LAION_decoupled.pt')
 else:
  t=time.perf_counter();idx=torch.load(ROOT/'.cache/stpq/cuda_v1'/ds/'decoupled.pt',map_location='cuda',weights_only=False);torch.cuda.synchronize()
  prep=dict(cache_load_s=time.perf_counter()-t,preparation_reused_from=f'V100/stpq/cuda_v1/{ds}/INDEX.json')
 rng=np.random.default_rng(100);sample=rng.choice(len(x),100000,replace=False);z=(x[sample]-c[labels[sample]]).double();ev=torch.linalg.eigvalsh(z.T@z/len(z)).flip(0);energy=float(ev[:idx['dh']].sum()/ev.sum());del z,ev
 dump(out/'INDEX.json',dict(resident_bytes=resident(idx),total_resident_bytes=sum(resident(idx).values()),preparation=prep,head_energy_fraction=energy,head_dim=idx['dh'],spectrum_source='100K base-only uncentered residual second moment'))
 fp,pf=controls.build(x,c,labels,'fp16');rb,pr=controls.build(x,c,labels,'rabitq');fp['ds']=rb['ds']=ds
 dump(out/'CONTROL_INDEX.json',{n:dict(resident_bytes=resident(ii),total_resident_bytes=sum(resident(ii).values()),preparation_s=p) for n,ii,p in [('fp16',fp,pf),('rabitq',rb,pr)]})
 def call(cfg,qq,tc,diag=False,details=False):
  m,lk,r=cfg
  if m in ('fp16','rabitq'):return controls.search(fp if m=='fp16' else rb,qq,tc)
  if m=='fp16_tiled':return v2.full_search(fp,qq,tc)
  if m=='v1':return v1.search(idx,qq,tc,r,lk,diagnose=diag,details=details)
  return v2.search(idx,qq,tc,r,lk,fused=m=='v2',diagnose=diag,details=details)
 allcfg=configs(ds);quality=[];mark(out,'quality')
 for tc in (32,64,128):
  for cfg in [cfg for cfg in allcfg if cfg[0]=='v2']:
   m,lk,r=cfg
   oi,out_scores,ex=call(cfg,q,tc,details=True);ri,rs,rx=call(('unfused',lk,r),q,tc,details=True)
   assert torch.equal(ex['candidates'],rx['candidates']) and torch.equal(ex['head_scores'],rx['head_scores']),(ds,cfg,tc,'merge')
   assert torch.equal(oi,ri) and torch.equal(out_scores,rs),(ds,cfg,tc,'fused output')
   # Independent torch full-tail scoring for every query, using the same shortlist.
   rec_ids=[];maxerr=0.
   qr=(q@idx['p']).half()
   for st in range(0,len(q),128):
    cand=ex['candidates'][st:st+128];valid=cand>=0;safe=cand.clamp_min(0).long()
    decoded=(idx['tail'][safe].float()*idx['scales'][safe].float().repeat_interleave(32,-1)).half()
    scores=(decoded.float()*qr[st:st+128,None,idx['dh']:].float()).sum(-1)+ex['head_scores'][st:st+128]
    scores.masked_fill_(~valid,-torch.inf);orig=idx['originals'][safe].long().masked_fill(~valid,-1)
    ts,ti=select(scores,orig,10);rec_ids.append(ti.cpu().numpy());maxerr=max(maxerr,float((ts-out_scores[st:st+128]).abs().max()))
   reference=np.concatenate(rec_ids);got=oi.cpu().numpy();same=float(np.all(np.sort(reference,1)==np.sort(got,1),axis=1).mean())
   rec=coverage(got,gt);rr=coverage(reference,gt)
   assert same==1 and rec==rr and maxerr<3e-5,(ds,cfg,tc,same,rec,rr,maxerr)
   # LOCAL_K12 must be the first12 entries of independently compiled v1 LOCAL_K16.
   if lk==12:
    _,_,old=v1.search(idx,q[:32],tc,r,16,details=True)
    expected=old['local_rows'].reshape(32,tc,16)[:,:,:12].reshape(32,-1)
    assert torch.equal(ex['local_rows'][:32],expected)
   quality.append(dict(top_c=tc,local_k=lk,R=r,recall=rec,torch_recall=rr,final_id_equal_fraction=same,score_max_error=maxerr,merge_exact=True))
   dump(out/'QUALITY.json',dict(passed=True,rows=quality));print('quality',quality[-1],flush=True)
 if ds=='GIST':
  audit=[]
  for tc in (32,64,128):
   ids,ss,_=v2.full_search(fp,q,tc);old,old_s,_=controls.search(fp,q,tc)
   eq=float((ids.sort(1).values==old.sort(1).values).all(1).float().mean())
   audit.append(dict(top_c=tc,old_recall=coverage(old.cpu().numpy(),gt),tiled_recall=coverage(ids.cpu().numpy(),gt),id_equal_fraction=eq,score_max_error=float((ss-old_s).abs().max())))
   assert eq==1,(tc,audit[-1])
  dump(out/'FP16_TILING_AUDIT.json',dict(passed=True,rows=audit))
 batches=[1000] if ds=='GIST' else [1000,10000];rows=[];stages=[]
 for batch in batches:
  qq=q[:batch];gg=gt[:batch]
  for cfg in allcfg:call(cfg,qq,16)
  mark(out,'timing',batch=batch)
  for direction in ('forward','reverse'):
   for tc in (TCS if direction=='forward' else TCS[::-1]):
    for cfg in (allcfg if direction=='forward' else allcfg[::-1]):
     ts=timing(lambda:call(cfg,qq,tc));ids,_,_=call(cfg,qq,tc);row=dict(dataset=ds,batch=batch,method=name(cfg),top_c=tc,direction=direction,recall=coverage(ids.cpu().numpy(),gg),time_s=float(np.mean(ts)),qps=batch/float(np.mean(ts)),**{f'trial{i}_s':t for i,t in enumerate(ts)})
     rows.append(row);csv_write(out/'POINTS.csv',rows);print('timing',row,flush=True)
  for tc in (32,64,128):
   for cfg in [cfg for cfg in allcfg if cfg[0] in ('v1','unfused','v2')]:
    _,_,ex=call(cfg,qq,tc,diag=True);stages.append(dict(dataset=ds,batch=batch,method=name(cfg),top_c=tc,**ex['ms']))
  csv_write(out/'STAGES.csv',stages)
 assert production=={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in production}
 # Adaptive policy stays calibration-owned; no threshold selected on these tests.
 adaptive=v2.AdaptiveSearch(fp,idx,energy,energy_threshold=None)
 assert adaptive.backend=='fp16'
 if ds=='SIFT':assert v2.AdaptiveSearch(fp,idx,energy,energy_threshold=0).backend=='fp16'
 dump(out/'ADAPTIVE.json',dict(default_backend=adaptive.backend,head_energy=energy,threshold=None,calibrated=False,dimension_gate_passed=x.shape[1]>=256))
 mark(out,'complete',points=len(rows),quality_cases=len(quality))
if __name__=='__main__':
 ds=sys.argv[1]
 try:run(ds)
 except Exception as e:
  (OUT/ds).mkdir(parents=True,exist_ok=True);mark(OUT/ds,'failed',error=repr(e));raise
