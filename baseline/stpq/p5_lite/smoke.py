from .common import *
import torch
from .calibrate import extension,merge
from baseline.stpq.p4_mode_a.api import extension as reference
from baseline.query_kernels.routing import prepare
def main():
 configure();torch.manual_seed(100);device='cuda';n=513;d=256;k=17;nq=37;tc=4
 labels=torch.arange(n,device=device)%k;order=labels.argsort(stable=True)
 counts=torch.bincount(labels,minlength=k);off=torch.cat([torch.zeros(1,device=device,dtype=torch.long),counts.cumsum(0)]).int()
 head=(torch.randn(n,d,device=device)*.1).half();qh=(torch.randn(nq,d,device=device)*.1).half()
 beta=(torch.randn(8,n,device=device)*.01).half();cl=torch.rand(nq,k,device=device).topk(tc,1).indices.int();vals=torch.rand(nq,tc,device=device)
 qi,ra,ptr,_,cs=prepare(cl,vals,k);ex=(torch.arange(nq,device=device)*3).int();rows=[]
 for lk in [16,32]:
  ss,ii=extension().prefix_scan(head,qh,off,qi,ra,ptr,cs,beta,tc,lk,ex)
  for j,h in enumerate(range(32,257,32)):
   s,i=reference('fp16').stage1(head[:,:h].contiguous(),qh[:,:h].contiguous(),off,qi,ra,ptr,cs,beta[j],tc,lk,True,ex)
   mask=torch.isfinite(s)&torch.isfinite(ss[j]);err=float((s[mask]-ss[j][mask]).abs().max())
   exact=bool(torch.equal(i,ii[j]));self_excluded=not bool((ii[j]==ex[:,None]).any())
   a,_=merge(ss[j],ii[j],order,min(32,tc*lk));b,_=merge(s,i,order,min(32,tc*lk))
   rows.append(dict(h=h,lk=lk,maximum_score_error=err,local_ids_equal=exact,global_ids_equal=bool(torch.equal(a,b)),self_excluded=self_excluded))
 assert all(r['local_ids_equal'] and r['global_ids_equal'] and r['self_excluded'] and r['maximum_score_error']<1e-5 for r in rows),rows
 dump(OUT/'SMOKE_TEST.json',dict(status='PASS',cases=rows,includes='non16 row/query tails, 32D prefixes, local16/32, ID exclusion before local cutoff',gpu=torch.cuda.get_device_name()))
 print('SMOKE PASS',flush=True)
if __name__=='__main__':main()
