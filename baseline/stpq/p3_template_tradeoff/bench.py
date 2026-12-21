"""Interleaved synchronized wall-clock groups; no performance proxies."""
import os,time
import numpy as np,torch
from .common import *
from .api import search
from .evaluate import hit_counts

def exclusive():
 import pynvml as nv
 nv.nvmlInit();uuid=os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0];h=nv.nvmlDeviceGetHandleByUUID(uuid)
 foreign=[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h) if p.pid!=os.getpid()]
 if foreign:raise RuntimeError('GPU no longer exclusive; own worker stops safely: '+str(foreign))
 return uuid

def measure(items,q,gt,tc,r,lk,path):
 path=Path(path);path.mkdir(parents=True,exist_ok=True);rawpath=path/'RAW.json'
 if rawpath.exists():raw=read(rawpath)
 else:raw=[]
 done={(x['round'],x['direction'],x['config_id']) for x in raw};names=list(items);uuid=exclusive()
 for rnd in range(5):
  for direction,order in [('forward',names),('reverse',names[::-1])]:
   for name in order:
    if (rnd,direction,name) in done:continue
    exclusive();idx,mode=items[name]
    for _ in range(2):search(idx,q,tc,r,lk,mode)
    torch.cuda.synchronize();t=time.perf_counter()
    for _ in range(3):ids,_,_=search(idx,q,tc,r,lk,mode)
    torch.cuda.synchronize();sec=(time.perf_counter()-t)/3
    got=ids.cpu().numpy();assert got.min()>=0 and got.max()<len(idx['mapping'])+len(idx['zeros'])
    raw.append(dict(config_id=name,round=rnd,direction=direction,seconds=sec,top_c=tc,R=r,local_k=lk,batch=len(q),recall=float(hit_counts(got,gt).mean()/10),gpu_uuid=uuid,pid=os.getpid(),timestamp=time.time()))
    dump(rawpath,raw)
 rows=[]
 for name in names:
  vals=np.array([x['seconds'] for x in raw if x['config_id']==name]);rows.append(dict(config_id=name,top_c=tc,R=r,local_k=lk,batch=len(q),seconds_median=float(np.median(vals)),seconds_q25=float(np.quantile(vals,.25)),seconds_q75=float(np.quantile(vals,.75)),qps=len(q)/float(np.median(vals)),recall=next(x['recall'] for x in raw if x['config_id']==name),groups=len(vals)))
 write_csv(path/'SUMMARY.csv',rows);return rows

def stages(idx,q,tc,r,lk,mode):
 vals=[]
 for _ in range(2):search(idx,q,tc,r,lk,mode)
 for _ in range(10):
  exclusive();_,_,e=search(idx,q,tc,r,lk,mode,diagnose=True);vals.append(e['ms'])
 return dict(samples=vals,median_ms={k:float(np.median([v[k] for v in vals])) for k in vals[0]})
