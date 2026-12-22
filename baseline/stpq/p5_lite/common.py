from pathlib import Path
import os, json, hashlib, csv, time
import numpy as np
ROOT=Path('/home/lwx'); CODE=Path(__file__).resolve().parent
RUN=os.environ.get('STPQ_P5_RUN','run_20261222_01')
OUT=ROOT/'V100/stpq/p5_lite'/RUN
CACHE=Path('/tmp/lwx_stpq_p5')/RUN
P4=ROOT/'V100/stpq/p4_mode_a/run_20261222_01'
PY=ROOT/'.conda/envs/TCR/bin/python'
DATASETS=['DEEP256','DBPEDIA','COHERE','GIST','LAION_S100','LAION_S101','LAION_S102']
TCS=[4,8,16,24,32,48,64,96,128,256,512,1024,2000]
RS={d:([128,256] if d.startswith('LAION') else [32,64,128] if d=='COHERE' else [16,32,64,128] if d=='GIST' else [32,64,128,256]) for d in DATASETS}
LK={d:16 if d=='GIST' else 32 for d in DATASETS}
TARGETS={d:([.95,.95814,.97] if d.startswith('LAION') else [.96517] if d=='COHERE' else [.912] if d=='GIST' else [.95,.97]) for d in DATASETS}
def read(p):return json.loads(Path(p).read_text())
def dump(p,a):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(a,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def csv_write(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
 tmp.replace(p)
def configure():
 os.environ['PATH']=str(PY.parent)+':'+os.environ.get('PATH','')
 os.environ.setdefault('CUDA_HOME',str(PY.parent.parent));os.environ.setdefault('TORCH_CUDA_ARCH_LIST','7.0')
 os.environ.setdefault('TORCH_EXTENSIONS_DIR',str(CACHE/'extensions'));os.environ.setdefault('MAX_JOBS','2')
 import torch
 torch.set_num_threads(4);torch.manual_seed(100)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
def sync_time():
 import torch
 torch.cuda.synchronize();return time.perf_counter()
def lock():
 p=OUT/'EXPERIMENT_LOCK.json';assert sha(p)==(OUT/'EXPERIMENT_LOCK.sha256').read_text().strip();return read(p)
def approval():assert read(OUT/'APPROVAL.json')['formal_timing_approved']
def config(dims):
 return dict(config_id='A_'+'_'.join(map(str,dims)),family='A',bits=[16,8,4],dims=list(dims),stage1_dim=dims[0],active_segments=1,average_bits=sum(a*b for a,b in zip(dims,[16,8,4]))/sum(dims),degenerate=False)
def resident(meta,dims):
 n,nn,k,d=meta['n'],meta['nonzero_n'],meta['nclusters'],sum(dims)
 h,m,t=dims
 return nn*(2*h+m+t//2+8+4+4)+nn*8+(n-nn)*8+(k+1)*4+k*d*4+k*4+d*d*4
def supported(dims):
 h,m,t=dims
 return 0<h<=256 and min(m,t)>=32 and all(x%32==0 for x in dims)
def allocation(meta,h,cap):
 d=meta['d'];minimum_m=32
 if h<32 or h%32 or h>min(256,d-64):return None
 # B*D is an integer, including the B_min > 8 case.
 budget_payload=max(8*d,4*d+12*h+4*minimum_m)
 mmax=min(d-h-32,32*((budget_payload-4*d-12*h)//128))
 for m in range(mmax,minimum_m-1,-32):
  dims=[h,m,d-h-m]
  if supported(dims) and resident(meta,dims)<=cap:
   return dict(**config(dims),resident_bytes=resident(meta,dims),payload_budget_numerator=budget_payload,payload_budget_denominator=d,m_max=mmax)
 return None
def decide(meta,coverage,cap):
 rows=[]
 for h in range(32,min(256,meta['d']-64)+1,32):
  c=allocation(meta,h,cap);v=coverage[str(h)]
  rows.append(dict(h=h,coverage=v,legal=c is not None,config=c,passes=v>=.990 and c is not None))
 good=[r for r in rows if r['passes']]
 return dict(selected=good[0]['config'] if good else None,widths=rows,status='SELECTED' if good else 'REJECT',reason=None if good else 'NO_LEGAL_SHAPE' if not any(r['legal'] for r in rows) else 'COVERAGE_INSUFFICIENT_WITHIN_CAP')
