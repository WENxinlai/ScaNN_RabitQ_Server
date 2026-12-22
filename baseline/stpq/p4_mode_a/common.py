"""P4 isolated paths, immutable configuration and artifact helpers."""
from pathlib import Path
import os,json,hashlib,time,csv,subprocess
import numpy as np
ROOT=Path('/home/lwx');CODE=Path(__file__).resolve().parent
RUN=os.environ.get('STPQ_P4_RUN','run_20261222_01')
OUT=ROOT/'V100/stpq/p4_mode_a'/RUN
CACHE=ROOT/'.cache/stpq/p4_mode_a'/RUN
TMP=Path('/tmp/lwx_stpq_p4')/RUN
PY=ROOT/'.conda/envs/TCR/bin/python'
OLD=ROOT/'V100/stpq/p3_template_tradeoff/run_20261221_01'
TCS=[4,8,16,24,32,48,64,96,128,256,512,1024,2000]
CAPS=[.75,.9,1.,1.2,1.5]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,a):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 t.write_text(json.dumps(a,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n');t.replace(p)
def write_csv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
def cfg(name,family,dims):
 b=[16,8,4] if family=='A' else [10,8,7];h=dims[0] if family=='A' else sum(dims[:2])
 assert all(d>0 and d%32==0 for d in dims)
 return dict(config_id=name,family=family,bits=b,dims=dims,stage1_dim=h,active_segments=1 if family=='A' else 2,average_bits=sum(x*y for x,y in zip(b,dims))/sum(dims),degenerate=False)
CONFIGS={
 'DEEP256':[cfg('A_'+ '_'.join(map(str,d)),'A',d) for d in [[32,160,64],[64,32,160],[64,64,128],[96,32,128],[96,64,96],[128,32,96],[128,64,64]]]+[cfg('B_'+ '_'.join(map(str,d)),'B',d) for d in [[64,64,128],[32,160,64]]],
 'DBPEDIA':[cfg('A_'+ '_'.join(map(str,d)),'A',d) for d in [[128,384,1024],[192,576,768],[256,512,768],[256,768,512],[256,960,320],[256,1152,128]]]+[cfg('B_'+ '_'.join(map(str,d)),'B',d) for d in [[128,128,1280],[224,32,1280]]]}
LAION_CONFIGS=[cfg('A800','A',[160,32,320]),cfg('A950','A',[224,32,256]),cfg('A1100','A',[256,128,128]),cfg('B3','B',[128,128,256])]
for seed in [100,101,102]:CONFIGS['LAION_S'+str(seed)]=LAION_CONFIGS
BUDGET={ds:((32,256,32) if ds.startswith('LAION') else (64,128,32)) for ds in CONFIGS}
def grid(ds):
 return [dict(config_id=c['config_id'],top_c=tc,R=r,local_k=32) for c in CONFIGS[ds] for tc in TCS for r in ([128,256] if ds.startswith('LAION') else [32,64,128,256]) if tc*32>=r]+[dict(config_id=n,top_c=tc,R=0,local_k=0) for n in ['cuVS individual','Full FP16'] for tc in TCS]
def require_approval():
 p=OUT/'APPROVAL.json';assert p.exists() and read(p)['formal_timing_approved'],'Formal timing awaiting explicit user confirmation'
HERE=CODE;PYTHON=PY;FROZEN={};PRIMARY=[]
def configure():
 os.environ['PATH']=str(PY.parent)+':'+os.environ.get('PATH','')
 os.environ.setdefault('CUDA_HOME',str(PY.parent.parent));os.environ.setdefault('TORCH_CUDA_ARCH_LIST','7.0');os.environ.setdefault('MAX_JOBS','2')
 os.environ.setdefault('TORCH_EXTENSIONS_DIR',str(TMP/'extensions'))
 import torch
 torch.set_num_threads(4);torch.manual_seed(100)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 def noop():pass

def lock():
 p=OUT/'EXPERIMENT_LOCK.json';assert sha(p)==(OUT/'EXPERIMENT_LOCK.sha256').read_text().strip();return read(p)
def sync_time():
 import torch
 torch.cuda.synchronize();return time.perf_counter()
