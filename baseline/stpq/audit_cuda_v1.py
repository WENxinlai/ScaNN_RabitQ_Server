"""Post-run output audit and the six observed >5% order-gap checks; no new grid."""
import sys,csv,json,time,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(HERE),str(ROOT)]
import numpy as np
import torch
from build_decoupled import data,CONFIG
from decoupled import search
import baselines_cuda
from bench_decoupled import timing
from decoupled_feasibility import select,coverage,csv_write
from offline_feasibility import dump
OUT=ROOT/'V100/stpq/cuda_v1'
@torch.no_grad()
def run(ds):
 torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 xn,qn,gt,cn,ln,_=data(ds)
 x,q,c=[torch.from_numpy(np.array(v,copy=True)).cuda() for v in (xn,qn,cn)];labels=torch.from_numpy(ln.astype('int64')).cuda()
 idx=torch.load(ROOT/'.cache/stpq/cuda_v1'/ds/'decoupled.pt',map_location='cuda',weights_only=False)
 fp,_=baselines_cuda.build(x,c,labels,'fp16');rb,_=baselines_cuda.build(x,c,labels,'rabitq');fp['ds']=rb['ds']=ds
 def call(m,qq,tc):
  return baselines_cuda.search(fp if m=='fp16' else rb,qq,tc) if m in ('fp16','rabitq') else search(idx,qq,tc,CONFIG[ds][1],int(m.removeprefix('decoupled')))
 # Independent exact representation scores for four real queries, all selected candidates.
 audit=[];testq=q[:4];tc=32;cs=testq@c.T;cl=cs.topk(tc,1).indices
 for method,ii in [('fp16',fp),('rabitq',rb)]:
  ids,ss,_=call(method,testq,tc);offset=ii['offsets'].cpu().numpy()
  for qi in range(4):
   blocks=[torch.arange(int(offset[j]),int(offset[j+1]),device='cuda') for j in cl[qi].tolist()];rows=torch.cat(blocks)
   orig=ii['originals'][rows].long()
   if method=='fp16':scores=testq[qi].half().float()@ii['vectors'][rows].float().T
   else:
    qr=(testq.half()@ii['p']);bias=(qr.sum(1,keepdim=True)*127.5).half()
    dots=qr[qi].float()@ii['codes'][rows].float().T
    scores=cs[qi,labels[orig]]+ii['scales'][rows].float()*(dots-bias[qi].float())*ii['norms'][rows].float()
   rs,ri=select(scores[None],orig[None],10)
   equal=torch.equal(torch.sort(ri[0]).values,torch.sort(ids[qi].long()).values)
   # Compare CUDA scores to reference for exactly its returned IDs, even in ties.
   order=torch.argsort(orig);loc=torch.searchsorted(orig[order],ids[qi].long());expected=scores[order[loc]]
   err=float((expected-ss[qi]).abs().max())
   audit.append(dict(method=method,query_id=qi,ids_equal=equal,score_max_error=err,torch_ids=ri[0].tolist(),cuda_ids=ids[qi].tolist()))
   assert equal and err<3e-5,(ds,method,qi,audit[-1])
 dump(OUT/ds/'BASELINE_OUTPUT_AUDIT.json',dict(passed=True,rows=audit))
 checks=[r for r in csv.DictReader((OUT/'ALL_POINTS.csv').open()) if r['dataset']==ds and float(r['relative_order_gap'])>.05]
 result=[]
 for direction in ('forward','reverse'):
  for row in (checks if direction=='forward' else checks[::-1]):
   m=row['method'];b=int(row['batch']);tc=int(row['top_c']);qq=q[:b]
   ts=timing(lambda:call(m,qq,tc));ids,_,_=call(m,qq,tc)
   r=dict(dataset=ds,batch=b,method=m,top_c=tc,direction='recheck_'+direction,recall=coverage(ids.cpu().numpy(),gt[:b]),time_s=np.mean(ts),qps=b/np.mean(ts),trial0_s=ts[0],trial1_s=ts[1],trial2_s=ts[2]);result.append(r);print(r,flush=True)
 if result:csv_write(OUT/ds/'RECHECK_POINTS.csv',result)
 dump(OUT/ds/'POSTRUN_AUDIT.json',dict(passed=True,recheck_configurations=len(checks),pid=os.getpid()))
if __name__=='__main__':run(sys.argv[1])
