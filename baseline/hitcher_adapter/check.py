"""Small deterministic correctness cases; does not publish performance measurements."""
import argparse, hashlib, json, os, re, subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def fbin(path,x):
 with path.open('wb') as f:
  np.array(x.shape,dtype=np.int32).tofile(f);x.astype('float32').tofile(f)
def verify(x,q,ids,scores,probes,labels,k):
 assert ids.shape==(len(q),k) and np.all((ids>=0)&(ids<len(x)))
 assert all(len(set(r))==k for r in ids), 'Duplicate returned ID'
 errs=[];cover=[];ties=0
 for i in range(len(q)):
  cand=np.flatnonzero(np.isin(labels,probes[i]))
  assert np.all(np.isin(ids[i],cand)), 'Returned ID outside selected clusters'
  distances=np.sum((x[cand].astype('float64')-q[i].astype('float64'))**2,axis=1)
  sort=np.lexsort((cand,distances));gt=cand[sort[:k]];boundary=distances[sort[k-1]]
  actual=np.sum((x[ids[i]].astype('float64')-q[i].astype('float64'))**2,axis=1)
  assert np.all(actual<=boundary+2e-5), 'Incorrect top-k within selected candidates'
  errs.append(float(np.max(np.abs(actual-scores[i]))));assert errs[-1]<2e-5, 'Score mismatch'
  cover.append(len(set(gt)&set(ids[i]))/k)
  ties+=int(np.count_nonzero(np.abs(distances-boundary)<=1e-10)>1)
 return dict(valid=True,candidate_recall_mean=float(np.mean(cover)),max_score_abs_error=max(errs),
             tie_boundary_queries=ties,tie_aware_topk_passed=True,invalid_ids=0,duplicate_ids=0)

def main():
 p=argparse.ArgumentParser();p.add_argument('--binary',type=Path,required=True);p.add_argument('--gpu',required=True)
 p.add_argument('--library',type=Path,default=ROOT/'.cache/similarity_join_20261029/Hitcher/build_v100/faiss/libfaiss.so')
 p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
 a=p.parse_args();a.cache=a.cache.resolve();a.output=a.output.resolve();a.cache.mkdir(parents=True,exist_ok=False);a.output.mkdir(parents=True,exist_ok=False)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1')
 env['LD_LIBRARY_PATH']=str(ROOT/'.conda/envs/TCR/lib')+':'+env.get('LD_LIBRARY_PATH','')
 audited=[a.binary.resolve(),a.library.resolve(),Path(__file__).resolve(),Path(__file__).with_name('check_driver.cpp'),Path(__file__).with_name('result_completion.patch')]
 hashes={str(path):digest(path) for path in audited}
 (a.output/'RUN_FILES.json').write_text(json.dumps(hashes,indent=2)+'\n')
 records=[]
 for dim in [128,200,512]:
  rng=np.random.default_rng(100+dim);x=rng.normal(size=(4096,dim)).astype('float32');q=rng.normal(size=(65,dim)).astype('float32')
  x/=np.linalg.norm(x,axis=1,keepdims=True);q/=np.linalg.norm(q,axis=1,keepdims=True)
  x[1]=x[0];q[0]=x[0] # Distinct IDs of equal vectors must remain eligible.
  folder=a.cache/f'd{dim}';folder.mkdir();prefix=folder/'base';fbin(folder/'base.fbin',x);fbin(folder/'query.fbin',q)
  def run(args,log):
   with log.open('w') as f:subprocess.run([str(a.binary.resolve()),*map(str,args)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
  prepared={}
  for nlist,nprobe,pack,offload in [(16,16,8,0),(16,4,8,0),(16,16,1,0),(16,16,8,1),(2,2,8,0)]:
   prefix=folder/f'base_nlist{nlist}'
   if nlist not in prepared:
    run(['prepare',folder/'base.fbin',prefix,nlist],a.output/f'd{dim}_nlist{nlist}_prepare.log')
    packed=np.fromfile(str(prefix)+'.id',dtype='int64');assert packed[0]==len(x)
    labels=np.full(len(x),-1);pos=1;sizes=[]
    for c in range(nlist):
     n=int(packed[pos]);pos+=1;labels[packed[pos:pos+n]]=c;pos+=n;sizes.append(n)
    assert pos==len(packed) and np.all(labels>=0)
    prepared[nlist]=(labels,sizes)
   labels,sizes=prepared[nlist]
   tag=f'd{dim}_n{nlist}_p{nprobe}_pack{pack}_cpu{offload}';out=folder/tag
   vals=dict(index_file=str(prefix)+'.index',id_file=str(prefix)+'.id',vec_file=str(prefix)+'.vec',query_file=folder/'query.fbin',
     dtype='float32',topk=10,nprobe=nprobe,num_warmup=0,num_queries=len(q),qps=1000,batch_size=16,
     max_bottom_batch_size=8,max_pack_num=pack,max_transfering_batch_size=8,num_cpu_threads=2,num_gpu=1,
     kernel_mode='cc',cpu_offload=offload,max_schedule_wait_time=0.01,select_policy='default',
     cpu_profile_file='unused',gpu_profile_file='unused',comm_profile_file='unused')
   cfg=folder/(tag+'.ini');cfg.write_text('[DEFAULT]\n'+'\n'.join(f'{k} = {v}' for k,v in vals.items())+'\n')
   run(['check',cfg,out,2],a.output/(tag+'.log'))
   log=(a.output/(tag+'.log')).read_text()
   cpu_counts=re.findall(r'cpu worker finish task number: (\d+)',log)
   assert len(cpu_counts)==1, 'Missing CPU completion audit'
   cpu_tasks=int(cpu_counts[0])
   if offload:assert cpu_tasks>0, 'CPU offload enabled but unexercised'
   for rep in range(2):
    ids=np.fromfile(str(out)+f'_{rep}.ids',dtype='int64').reshape(len(q),10)
    scores=np.fromfile(str(out)+f'_{rep}.scores',dtype='float32').reshape(len(q),10)
    probes=np.fromfile(str(out)+f'_{rep}.probes',dtype='int64').reshape(len(q),nprobe)
    assert np.all((probes>=0)&(probes<nlist)) and all(len(set(row))==nprobe for row in probes)
    check=verify(x,q,ids,scores,probes,labels,10)
    assert 0 in ids[0] and 1 in ids[0], 'Cross-set search must preserve both equal-vector IDs'
    records.append(dict(case=tag,rep=rep,n_base=len(x),dim=dim,n_query=len(q),nlist=nlist,nprobe=nprobe,pack=pack,cpu_offload=offload,
       cpu_finished_tasks_two_repeats=cpu_tasks,cluster_sizes=sizes,full_reference=nprobe==nlist,
       **check,ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
   (a.output/'CORRECTNESS.json').write_text(json.dumps(dict(status='running',cases=records),indent=2)+'\n')
   print('PASS',tag,flush=True)
 assert all(digest(path)==hashes[str(path)] for path in audited), 'Implementation changed during checks'
 (a.output/'CORRECTNESS.json').write_text(json.dumps(dict(status='passed',purpose='Correctness only; no performance conclusions',
  binary_sha256=digest(a.binary),library_sha256=digest(a.library),implementation_unchanged=True,gpu=a.gpu,cases=records),indent=2)+'\n')
if __name__=='__main__':main()
