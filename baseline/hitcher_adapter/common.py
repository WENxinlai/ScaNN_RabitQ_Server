"""Shared data/provenance utilities for the confirmed T2I host-to-host grid."""
import hashlib,json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
NPROBES=[1,2,4,8,16,32,64,128,256,512,1000]
TOPC=[8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,768,1024]

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def fbin(p,x):
 with Path(p).open('wb') as f:np.array(x.shape,dtype='int32').tofile(f);x.astype('float32',copy=False).tofile(f)
def read_fbin(p):
 n,d=np.fromfile(p,dtype='int32',count=2);return np.memmap(p,dtype='float32',mode='r',offset=8,shape=(int(n),int(d)))
def quality(ids,gt,n):
 ids=ids.astype('int64');assert ids.shape==gt.shape
 bad=int(np.count_nonzero((ids<0)|(ids>=n)));dup=int(np.count_nonzero(np.diff(np.sort(ids,axis=1),axis=1)==0))
 return dict(recall_at_10=float((gt[:,:,None]==ids[:,None,:]).any(2).mean()),invalid_ids=bad,duplicate_ids=dup,valid=bad==dup==0)
def timing(v):
 v=np.array(v,dtype='float64');return dict(median_s=float(np.median(v)),q25_s=float(np.quantile(v,.25)),q75_s=float(np.quantile(v,.75)),min_s=float(v.min()),max_s=float(v.max()),raw_s=v.tolist())
def source_hashes():
 paths=[ROOT/'scann_indexing.py',ROOT/'gemini_quantize.py',ROOT/'integration_copy.py',ROOT/'baseline/benchmark_similarity_join.py',ROOT/'baseline/benchmark_index_build.py']
 for d in ['baseline/hitcher_adapter','baseline/query_kernels','baseline/index_build_kernels']:
  paths.extend(p for p in (ROOT/d).rglob('*') if p.suffix in ['.py','.cu','.cpp','.patch'])
 paths.extend([ROOT/'.cache/similarity_join_20261029/Hitcher/build_v100/faiss/libfaiss.so',ROOT/'.cache/similarity_join_20261029/check_build/hitcher_formal'])
 return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def check_sources(hashes):
 for p,h in hashes.items():assert sha(ROOT/p)==h, 'Source changed: '+p

def ini(path,prefix,query,batch,nprobe,smoke=False):
 vals=dict(index_file=str(prefix)+'.index',id_file=str(prefix)+'.id',vec_file=str(prefix)+'.vec',query_file=query,dtype='float32',topk=10,nprobe=nprobe,num_warmup=2,num_queries=batch,qps=1000,batch_size=64,max_bottom_batch_size=2048,max_pack_num=8,max_transfering_batch_size=8,num_cpu_threads=16,num_gpu=1,kernel_mode='cc',cpu_offload=1,max_schedule_wait_time=.01,select_policy='default',cpu_profile_file='unused',gpu_profile_file='unused',comm_profile_file='unused')
 Path(path).write_text('[DEFAULT]\n'+'\n'.join(f'{k} = {v}' for k,v in vals.items())+'\n')
