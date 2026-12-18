from functools import lru_cache
import torch
from torch.utils.cpp_extension import load
from baseline.query_kernels.routing import prepare
from baseline.stpq.fixed_cuvs_partition.ours import route,merge_zero
from baseline.stpq.tri_tier_v3 import api as prod_a
from baseline.stpq.decoupled_sc_v3 import api as prod_b
from .common import *
@lru_cache(None)
def extension(family='packed'):
 names=['packed_bindings.cpp','stage1_packed.cu','fused_packed.cu'] if family=='packed' else ['fp16_bindings.cpp','stage1_fp16_exclude.cu','fused_fp16.cu']
 return load(name='stpq_p2_execution_'+family,sources=[str(HERE/'cuda'/n) for n in names],extra_cflags=['-O3'],
  extra_cuda_cflags=['-O3','--fmad=false','--ptxas-options=-v'],verbose=True)

@torch.no_grad()
def search(index,q,tc,r,lk,mode=0,details=False,diagnose=False,use_beta=True,exclude=None,backend=None):
 backend=backend or index.get('backend','packed')
 if exclude is None and backend in ['production_a','production_b']:
  return (prod_a if backend=='production_a' else prod_b).search(index,q,tc,r,lk,mode,details,diagnose,use_beta)
 events=[]
 def mark():
  if diagnose:
   e=torch.cuda.Event(enable_timing=True);e.record();events.append(e)
 mark();qr=(q@index['p']).contiguous();qh=qr[:,:index['dh']].half().contiguous();mark()
 cl,vals=route(index['centers'],index['center_norms'],q,tc);mark()
 qi,ra,ptr,_,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(index['centers']));mark()
 if exclude is None:exclude=torch.empty(0,device=q.device,dtype=torch.int32)
 if 'head' in index:
  ext=extension('fp16');scores,rows=ext.stage1(index['head'],qh,index['offsets'],qi,ra,ptr,cs,index['beta_head'],tc,lk,use_beta,exclude)
 else:
  ext=extension('packed');scores,rows=ext.stage1(index['code0'],index['mid'],index['scale0'],index['scale_mid'],qh,index['offsets'],qi,ra,ptr,cs,index['beta_head'],tc,lk,use_beta,index['d0'],index['b0'],index['b1'],exclude)
 mark()
 if 'head' in index:
  ids,out,ci,hs,fs=ext.fused(scores,rows,index['mid'],index['far'],index['scale_mid'],index['scale_far'],qr,index['head'],index['beta_head'],index['beta_aux'],index['originals'],lk,r,mode,details)
 else:
  ids,out,ci,hs,fs=ext.fused(scores,rows,index['code0'],index['mid'],index['far'],index['scale0'],index['scale_mid'],index['scale_far'],qr,index['beta_head'],index['beta_aux'],index['originals'],lk,r,mode,details,index['d0'],index['b0'],index['b1'],index.get('bf',7))
 ids=merge_zero(ids,out,index['mapping'],index['zeros'],q);mark();extra={}
 if diagnose:
  events[-1].synchronize();extra['ms']={name:events[j].elapsed_time(events[j+1]) for j,name in enumerate(['preprocess','coarse','routing','stage1','merge_rerank'])}
 if details:extra.update(clusters=cl,local_scores=scores,local_rows=rows,candidates=ci,head_scores=hs,rerank_scores=fs,qr=qr)
 return ids,out,extra
