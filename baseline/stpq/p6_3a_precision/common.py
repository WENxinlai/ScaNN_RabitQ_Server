from baseline.stpq.p6_build_profile.common import (ROOT,PY,DATASETS,DIMS,config,read,dump,ah,sha,csv_write,exclusive,configure,OUT as P6)
from pathlib import Path
import numpy as np
import os,sys,json,time,subprocess,csv,itertools
RUN=os.getenv('P63_RUN','run_20261223_01')
CODE=Path(__file__).parent
OUT=ROOT/'V100/stpq/p6_3a_precision'/RUN
CACHE=ROOT/'.cache/stpq/p6_3a_precision'/RUN
P4=ROOT/'V100/stpq/p4_mode_a/run_20261222_01'
P2=ROOT/'V100/stpq/p2_allocation_execution/p2_2'
M=['G41','M1','R4.0']
F=['G41','M1','G5','G3','R2.6','R2.8','R3.0','R3set','CF']
PREC=['P00','P10','P01','P11']
RHO=[.55+.45*j/40 for j in range(41)]
GRIDS=dict(G41=list(range(41)),M1=[40],G5=[0,10,20,30,40],G3=[0,20,40],CF=list(range(0,41,5)))
RMS={'R4.0':[4.],'R2.6':[2.6],'R2.8':[2.8],'R3.0':[3.],'R3set':[2.6,2.8,3.]}
COUNT={**{k:len(v) for k,v in {**GRIDS,**RMS}.items()},'CF':13}
POINTS=dict(DBPEDIA=[(128,128,.95),(256,128,.97),(512,256,None)],GIST=[(64,64,.912),(256,64,None)],DEEP256=[(48,128,.95),(96,64,.97),(256,256,None)],COHERE=[(96,128,.96517),(128,128,None)],LAION_S100=[(48,128,.95),(64,128,.95814),(96,256,.97),(256,256,None)])
def rows(p):
 with open(p) as f:return list(csv.DictReader(f))
def lock():
 p=OUT/'EXPERIMENT_LOCK.json'
 assert sha(p)==p.with_suffix('.sha256').read_text().strip()
 return read(p)
def spec(m,f,p):return '_'.join((m,f,p))
def device_setup():
 os.environ['TORCH_EXTENSIONS_DIR']=str(CACHE/'extensions')
 configure()
 import torch
 assert not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32
 assert 'V100-SXM2-32GB' in torch.cuda.get_device_name()
 return exclusive()
