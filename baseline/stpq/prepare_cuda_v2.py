"""Leakage-free LAION image split; new partition/PCA never sees held-out queries."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'baseline/stpq')]
import numpy as np
import torch
from decoupled_v2 import normalized
from decoupled_feasibility import select
from offline_feasibility import dump,sha
CACHE=ROOT/'.cache/stpq/cuda_v2';OUT=ROOT/'V100/stpq/cuda_v2/LAION'
@torch.no_grad()
def run():
 torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;CACHE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 raw=np.load(ROOT/'LAION/img_emb_0.npy',mmap_mode='r');assert raw.shape==(1000448,512)
 xn=normalized(raw[:990448]);qn=normalized(raw[990448:]);x=torch.from_numpy(xn).cuda();q=torch.from_numpy(qn).cuda()
 rng=np.random.default_rng(100);sample=rng.choice(len(x),100000,replace=False);train=x[sample];initial=rng.choice(len(train),2000,replace=False);c=train[initial].clone()
 def assign(z):
  cn=(c*c).sum(1);return torch.cat([((v*v).sum(1)[:,None]+cn[None]-2*v@c.T).argmin(1) for v in z.split(4096)])
 start=time.perf_counter();shifts=[]
 for it in range(20):
  labels=assign(train);sums=torch.zeros_like(c);sums.index_add_(0,labels,train);cnt=torch.bincount(labels,minlength=2000)
  new=torch.where(cnt[:,None]>0,sums/cnt.clamp_min(1)[:,None],c);shifts.append(float((new-c).norm()));c=new
  dump(OUT/'PREPARE_PROGRESS.json',dict(stage='kmeans',iteration=it+1));print('kmeans',it+1,flush=True)
 labels=assign(x);torch.cuda.synchronize();partition_s=time.perf_counter()-start
 cn=c.cpu().numpy();ln=labels.cpu().numpy();np.savez(CACHE/'LAION_partition.npz',centers=cn,labels=ln)
 result=[]
 for st in range(0,len(q),128):
  qq=q[st:st+128];bs=torch.empty((len(qq),0),device='cuda');bi=torch.empty((len(qq),0),device='cuda',dtype=torch.long)
  for xs in range(0,len(x),65536):
   scores=qq@x[xs:xs+65536].T;v,i=scores.topk(10,dim=1);i+=xs;bs,bi=select(torch.cat([bs,v],1),torch.cat([bi,i],1),10)
  result.append(bi.cpu().numpy())
 gt=np.concatenate(result);np.save(CACHE/'LAION_gt.npy',gt)
 audit=[]
 for qi in np.linspace(0,len(q)-1,8,dtype=int):
  # Chunk FP64 audit avoids keeping an extra whole FP64 database on device.
  s=torch.cat([q[qi].double()@v.double().T for v in x.split(65536)])
  ids=select(s[None],torch.arange(len(x),device='cuda')[None],10)[1].cpu().numpy()[0]
  audit.append(dict(query_id=int(qi),gt_overlap=float(np.isin(gt[qi],ids).mean())))
 assert all(a['gt_overlap']==1 for a in audit)
 manifest=dict(base_path='LAION/img_emb_0.npy',base_rows=[0,990448],query_rows=[990448,1000448],source_id_overlap=0,base_count=len(x),query_count=len(q),dimension=512,
  metric='normalized cosine',K=2000,seed=100,training_samples=100000,iterations=20,training_base_only=True,partition='ordinary GPU KMeans, fixed common partition',
  base_sha256=sha(xn),query_sha256=sha(qn),centers_sha256=sha(cn),labels_sha256=sha(ln),gt_sha256=sha(gt),training_ids_sha256=sha(sample),initial_ids_sha256=sha(sample[initial]),
  shifts=shifts,partition_preparation_s=partition_s,fp64_gt_audit=audit)
 dump(CACHE/'LAION_manifest.json',manifest);dump(OUT/'PREPARE.json',manifest);print('COMPLETE',flush=True)
if __name__=='__main__':run()
