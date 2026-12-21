"""Isolated P1 experiment constants and artifact utilities."""
from pathlib import Path
import os,json,csv,hashlib,time,subprocess
import numpy as np
ROOT=Path('/home/lwx');HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('STPQ_P3_OUTPUT',str(ROOT/'V100/stpq/p3_template_tradeoff'/os.environ.get('STPQ_P3_RUN','run_20261221_01'))));CACHE=Path(os.environ.get('STPQ_P3_CACHE',str(OUT/'.cache')))
PYTHON=ROOT/'.conda/envs/TCR/bin/python'
PRIMARY=['LAION','COHERE','GIST'];DATASETS=PRIMARY+['OPENAI','DEEP']
BUDGET={'LAION':(32,256,32),'COHERE':(96,128,32),'GIST':(64,64,16),'OPENAI':(64,64,32),'DEEP':(64,128,128)}
FP16={'LAION':.96014,'COHERE':.96717,'GIST':.91400}
TCS=[4,8,16,24,32,48,64,96,128,256,512,1024,2000]
RGRID={'COHERE':[32,64,128],'GIST':[16,32,64,128]}
FROZEN={'LAION':([10,8,7],[128,128,256]),'COHERE':([16,8,4],[192,192,384]),'GIST':([16,8,4],[160,448,352])}
FORMAL={'LAION':[('B2',[9,7],[256,256]),('B3',[10,8,7],[128,128,256]),('B4',[9,9,7],[128,128,256])],
 'COHERE':[('A1',[16,8,4],[192,192,384]),('A2',[16,8,4],[160,288,320]),('B1',[10,8,7],[224,32,512])],
 'GIST':[('A1',[16,8,4],[160,448,352]),('A2',[16,8,4],[128,576,256]),('B1',[10,8,7],[224,32,704])]}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n');tmp.replace(p)
def read(p):return json.loads(Path(p).read_text())
def write_csv(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)
def cfg(bits,dims,name=None):
 a=1 if bits[0]==16 or len(bits)<=2 else 2
 key='_'.join(f'{d}b{b}' for d,b in zip(dims,bits))
 return dict(bits=list(bits),dims=list(dims),active_segments=a,stage1_dim=sum(dims[:a]),config_id=name or key,shape_id=key)
def configure():
 os.environ['PATH']=str(PYTHON.parent)+':'+os.environ.get('PATH','')
 os.environ.setdefault('TORCH_CUDA_ARCH_LIST','7.0');os.environ.setdefault('MAX_JOBS','2')
 os.environ.setdefault('TORCH_EXTENSIONS_DIR',str(CACHE/'extensions'))
 import torch
 torch.set_num_threads(4);torch.manual_seed(100)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
def lock():
 p=OUT/'EXPERIMENT_LOCK.json';assert sha(p)==(OUT/'EXPERIMENT_LOCK.sha256').read_text().strip();return read(p)
def protected():
 names=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
 return {s:sha(ROOT/s) for s in names if s and not s.startswith(('baseline/stpq/p3_template_tradeoff/','V100/stpq/p3_template_tradeoff/')) and (s.startswith(('baseline/stpq/','V100/stpq/')) or s in ['scann_indexing.py','gemini_quantize.py','integration_copy.py','PROJECT_MEMORY.md','HANDOFF_STATE.md'])}
def sync_time():
 import torch
 torch.cuda.synchronize();return time.perf_counter()
