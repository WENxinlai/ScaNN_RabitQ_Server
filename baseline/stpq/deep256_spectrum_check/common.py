from pathlib import Path
import hashlib,json,os,time,subprocess
import numpy as np
ROOT=Path('/home/lwx')
CODE=Path(__file__).resolve().parent
OUT=ROOT/'V100/stpq/deep256_spectrum_check/run_20261222_01'
CACHE=ROOT/'.cache/stpq/deep256_spectrum_check/run_20261222_01'
URL='https://www.cse.cuhk.edu.hk/systems/hash/gqr/dataset/deep1M.tar.gz'
PY=ROOT/'.conda/envs/TCR/bin/python'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
