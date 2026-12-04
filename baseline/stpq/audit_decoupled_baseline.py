"""Explain legacy-vs-current FP16 baseline rounding using identical candidates."""
import numpy as np
import torch
from decoupled_feasibility import ROOT,load,select,merge,dump

torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
xn,qn,gt,cn,ln,_=load('LAION',None)
x=torch.from_numpy(xn).cuda().half().float();q=torch.from_numpy(qn[:10000]).cuda();c=torch.from_numpy(cn).cuda()
cl=(q@c.T).topk(64,dim=1).indices.cpu().numpy();qh=q.half().float()
ranks=np.full((2000,len(q)),64,np.int16)
for j in range(64):ranks[cl[:,j],np.arange(len(q))]=j
order=np.argsort(ln,kind='stable');off=np.r_[0,np.bincount(ln,minlength=2000).cumsum()]
scores=[np.full((len(q),64,10),-np.inf,np.float32) for _ in range(2)]
ids=[np.full((len(q),64,10),-1,np.int32) for _ in range(2)]
maxdiff=0.;changed_scores=0;local_changed=0
with torch.no_grad():
 for cid in range(2000):
  qi=np.flatnonzero(ranks[cid]<64);xi=order[off[cid]:off[cid+1]]
  if not len(qi) or not len(xi):continue
  qit=torch.tensor(qi,device='cuda');xit=torch.tensor(xi,device='cuda')
  original=qh[qit]@x[xit].T
  oldv,oldi=select(original,xit.expand(len(qi),-1),10)
  newv=[];newi=[]
  for st in range(0,len(qi),256):
   qids=qit[st:st+256];ss=torch.empty((len(qids),0),device='cuda');ii=torch.empty((len(qids),0),device='cuda',dtype=torch.long)
   for t in range(0,len(xi),2048):
    xis=xit[t:t+2048];sc=qh[qids]@x[xis].T
    before=original[st:st+len(qids),t:t+len(xis)]
    maxdiff=max(maxdiff,float((sc-before).abs().max()));changed_scores+=int((sc!=before).sum())
    ss,ii=select(torch.cat([ss,sc],1),torch.cat([ii,xis.expand(len(qids),-1)],1),10)
   newv.append(ss);newi.append(ii)
  nv=torch.cat(newv);ni=torch.cat(newi);local_changed+=int((ni!=oldi).any(1).sum())
  for j,(s,i) in enumerate([(oldv,oldi),(nv,ni)]):scores[j][qi,ranks[cid,qi]]=s.cpu().numpy();ids[j][qi,ranks[cid,qi]]=i.cpu().numpy()
 result=dict(dataset='LAION',max_score_abs_diff=maxdiff,changed_score_elements=changed_scores,changed_local_top10_rows=local_changed,by_top_c={})
 for tc in [32,48,64]:
  old=merge(scores[0],ids[0],tc,10,10);new=merge(scores[1],ids[1],tc,10,10)
  rec=lambda ii:float((ii[:,:,None]==gt[:10000,None,:10]).any(1).mean())
  changed=np.flatnonzero((old!=new).any(1))
  result['by_top_c'][str(tc)]=dict(old_recall=rec(old),new_recall=rec(new),changed_query_ids=changed.tolist(),changed_old_ids=old[changed].tolist(),changed_new_ids=new[changed].tolist())
 dump(ROOT/'V100/stpq/decoupled_feasibility/BASELINE_SHAPE_AUDIT.json',result)
 print(result)
