"""Check new host-to-host driver against precise selected-candidate GT, no speed claims."""
import argparse,json,os,subprocess
from pathlib import Path
import numpy as np
from common import ROOT,ini,read_fbin,write,sha
from check import verify
p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);a.cache=a.cache.resolve();a.cache.mkdir(parents=True,exist_ok=False)
binary=ROOT/'.cache/similarity_join_20261029/check_build/hitcher_formal';env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,LD_LIBRARY_PATH=str(ROOT/'.conda/envs/TCR/lib'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');records=[]
for dim,nlist,nprobe in [(128,16,16),(200,16,4),(200,2,2),(512,2,2)]:
 old=ROOT/f'.cache/similarity_join_20261029/correctness_002/d{dim}';prefix=old/f'base_nlist{nlist}';tag=f'd{dim}_n{nlist}_p{nprobe}';cfg=a.cache/(tag+'.ini');ini(cfg,prefix,old/'query.fbin',65,nprobe)
 with (a.output/(tag+'.log')).open('w') as f:subprocess.run([str(binary),'query',str(cfg),str(a.cache/tag)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
 x,q=read_fbin(old/'base.fbin'),read_fbin(old/'query.fbin');packed=np.fromfile(str(prefix)+'.id',dtype='int64');labels=np.full(len(x),-1);pos=1
 for c in range(nlist):
  n=int(packed[pos]);pos+=1;labels[packed[pos:pos+n]]=c;pos+=n
 for rep in range(-2,5):
  stem=str(a.cache/tag)+f'_{rep}';ids=np.fromfile(stem+'.ids',dtype='int64').reshape(65,10);scores=np.fromfile(stem+'.scores',dtype='float32').reshape(65,10);probes=np.fromfile(stem+'.probes',dtype='int64').reshape(65,nprobe)
  v=verify(x,q,ids,scores,probes,labels,10);assert v['candidate_recall_mean']==1;records.append(dict(case=tag,rep=rep,**v))
 print('PASS',tag,flush=True)
write(a.output/'CORRECTNESS.json',dict(status='passed',purpose='timing bridge output correctness only',cases=records,binary_sha256=sha(binary),library_sha256=sha(ROOT/'.cache/similarity_join_20261029/Hitcher/build_v100/faiss/libfaiss.so')))
