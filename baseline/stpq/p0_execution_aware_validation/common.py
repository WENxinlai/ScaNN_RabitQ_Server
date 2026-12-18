from pathlib import Path
import csv,json,hashlib,os,time,subprocess
import numpy as np
ROOT=Path('/home/lwx');HERE=ROOT/'baseline/stpq/p0_execution_aware_validation'
OUT=ROOT/'V100/stpq/p0_execution_aware_validation';CACHE=ROOT/'.cache/stpq/p0_execution_aware_validation'
PYTHON=ROOT/'.conda/envs/TCR/bin/python'
DS=['LAION','COHERE','GIST'];BUDGET={'LAION':(32,256,32),'COHERE':(96,128,32),'GIST':(64,64,16)}
FROZEN={'LAION':([128,128,256],[10,8,7],2),'COHERE':([192,192,384],[16,8,4],1),'GIST':([160,448,352],[16,8,4],1)}
WIDTHS={'LAION':[128,160,192,224,256],'COHERE':[96,128,160,192,224,256],'GIST':[64,96,128,160,192,224,256]}
E1_GRID=[.60,.65,.70,.72,.75,.76,.77,.78,.80,.82,.85,.90]
E2_GRID=[.80,.85,.88,.90,.92,.94,.95,.96,.97,.98,.99]
PRIOR=ROOT/'V100/stpq/sec3_and_modeb_study'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def dump(p,j):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(j,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n');tmp.replace(p)
def read(p):return json.loads(Path(p).read_text())
def csvwrite(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)
def config(dims,bits,active,id):return dict(dims=dims,bits=bits,active_segments=active,stage1_dim=sum(dims[:active]),config_id=id)
def support(bits,dims,ds,h=None):
    h=h or (dims[0] if bits[0]==16 or len(bits)==2 else sum(dims[:2]));tc,r,lk=BUDGET[ds]
    if list(bits)==[16,8,4] and h==dims[0] and 0<h<=256 and h%16==0 and all(v>0 and v%4==0 for v in dims[1:]) and r<=128:
        return True,'Mode A generic dimensions; FP16 head, uint8 mid, packed uint4 far; R<=128'
    if list(bits)==[10,8,7] and list(dims)==[128,128,256] and sum(dims)==512 and h==256 and r<=256:
        return True,'Mode B fixed D512, strides 160/128/224 B, head256, R<=256'
    return False,'Requires new bit unpacking, execution boundary, shape, or R support'
def lock():
    p=OUT/'EXPERIMENT_LOCK.json';assert sha(p)==(OUT/'EXPERIMENT_LOCK.sha256').read_text().strip();return read(p)
def configure():
    import torch
    torch.set_num_threads(4);torch.manual_seed(100)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
def protected():
    paths=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    return {p:sha(ROOT/p) for p in paths if p and (p.startswith(('baseline/stpq/','V100/stpq/')) or p in ['scann_indexing.py','gemini_quantize.py','integration_copy.py','PROJECT_MEMORY.md','HANDOFF_STATE.md']) and not p.startswith(('baseline/stpq/p0_execution_aware_validation/','V100/stpq/p0_execution_aware_validation/'))}
