from pathlib import Path
import os,json,time,hashlib,csv,subprocess
import numpy as np
ROOT=Path('/home/lwx');CODE=Path(__file__).resolve().parent
RUN=os.environ.get('STPQ_P6_RUN','run_20261222_01')
OUT=ROOT/'V100/stpq/p6_build_profile'/RUN
CACHE=ROOT/'.cache/stpq/p6_build_profile'/RUN
PY=ROOT/'.conda/envs/TCR/bin/python'
P5=ROOT/'V100/stpq/p5_lite/run_20261222_01'
DATASETS=['DBPEDIA','GIST','DEEP256','COHERE','LAION_S100']
DIMS=dict(DBPEDIA=[192,576,768],GIST=[160,448,352],DEEP256=[64,64,128],COHERE=[192,192,384],LAION_S100=[224,32,256])
BUDGET=dict(DBPEDIA=(64,128,32),GIST=(64,64,16),DEEP256=(64,128,32),COHERE=(96,128,32),LAION_S100=(32,256,32))
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def csv_write(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
def configure():
 os.environ.setdefault('CUDA_HOME',str(PY.parent.parent));os.environ['PATH']=str(PY.parent)+':'+os.environ.get('PATH','');os.environ.setdefault('TORCH_EXTENSIONS_DIR',str(CACHE/'extensions'));os.environ.setdefault('TORCH_CUDA_ARCH_LIST','7.0');os.environ.setdefault('MAX_JOBS','2')
 import torch
 torch.set_num_threads(4);torch.manual_seed(100);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
def sync():
 import torch
 torch.cuda.synchronize();return time.perf_counter()
def exclusive():
 uuid=os.environ['CUDA_VISIBLE_DEVICES'];raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
 others=[l for l in raw.splitlines() if uuid in l and int(l.split(',')[0])!=os.getpid()]
 if others:raise RuntimeError('GPU no longer exclusive: '+str(others))
 return uuid
def config(ds):
 d=DIMS[ds];return dict(config_id='A_'+'_'.join(map(str,d)),dims=d,bits=[16,8,4],stage1_dim=d[0],active_segments=1,family='A')
