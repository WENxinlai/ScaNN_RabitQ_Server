"""Independent exhaustive synthetic local-k/Top-R reference; no formal timings."""
from .common import *
from .data import gpu,inventory
from .api import search
from .bench import exclusive
from baseline.stpq.equal_bit_p06.codec import pack,unpack
import torch

@torch.no_grad()
def main():
 configure();lock();exclusive();results=[];torch.manual_seed(100)
 for c in [c for ds in ['DEEP256','DBPEDIA','LAION_S100'] for c in CONFIGS[ds]]:
  n=517;k=11;nq=35;d=sum(c['dims']);h=c['stage1_dim'];parts=[];decoded=[]
  for w,b in zip(c['dims'],c['bits']):
   if w==0 or b==0:parts.append(None);decoded.append(torch.zeros(n,w,device='cuda'));continue
   if b==16:
    x=(torch.randn(n,w,device='cuda')*.03).half();parts.append(x);decoded.append(x.float())
   else:
    u=torch.randint(0,1<<b,(n,w),device='cuda',dtype=torch.int16);p=pack(u,b)
    assert torch.equal(unpack(p,b,w),u)
    scale=torch.rand(n,device='cuda')*.03/(1<<b)
    parts.append(dict(code=p,scale=scale));decoded.append((u.float()-((1<<b)-1)/2)*scale[:,None])
  full=torch.cat(decoded,1);head=full[:,:h].half().contiguous()
  centers=torch.randn(k,d,device='cuda')*.01;q=torch.randn(nq,d,device='cuda')*.1
  offsets=gpu([0,1,18,18,81,134,188,250,315,380,450,n]).int()
  labels=torch.repeat_interleave(torch.arange(k,device='cuda'),offsets[1:].long()-offsets[:-1].long())
  bh=(torch.randn(n,device='cuda')*.003).half();bd=(torch.randn(n,device='cuda')*.001).half()
  empty=lambda:torch.empty(n,0,device='cuda',dtype=torch.uint8)
  idx=dict(centers=centers,center_norms=centers.square().sum(1),p=torch.eye(d,device='cuda'),dh=h,
   offsets=offsets,originals=torch.arange(n,device='cuda',dtype=torch.int32),mapping=torch.arange(n,device='cuda'),
   zeros=torch.empty(0,device='cuda',dtype=torch.long),beta_head=bh,beta_aux=bd,backend='packed')
  if c['family']=='A':
   idx.update(head=head,mid=parts[1]['code'],scale_mid=parts[1]['scale'],
    far=empty() if parts[2] is None else parts[2]['code'],scale_far=parts[1]['scale'] if parts[2] is None else parts[2]['scale'])
  else:
   idx.update(code0=parts[0]['code'],scale0=parts[0]['scale'],d0=c['dims'][0],b0=c['bits'][0],b1=8)
   if c['family']=='B':idx.update(mid=parts[1]['code'],scale_mid=parts[1]['scale'],far=parts[2]['code'],scale_far=parts[2]['scale'],bf=7)
   else:idx.update(mid=empty(),scale_mid=parts[0]['scale'],far=empty() if parts[1] is None else parts[1]['code'],scale_far=parts[0]['scale'] if parts[1] is None else parts[1]['scale'],bf=4)
  ids,score,e=search(idx,q,k,256,32,mode=0,details=True)
  rows=e['local_rows'].long();valid=rows>=0;safe=rows.clamp_min(0)
  expected=(q[:,:h].half().float()[:,None,:]*head[safe].float()).sum(2)+(q[:,None,:]*centers[labels[safe]]).sum(2)+bh[safe].float()
  err=float((expected[valid]-e['local_scores'][valid]).abs().max());assert err<1e-4,(c['config_id'],err)
  ci=e['candidates'].long();safe=ci.clamp_min(0)
  ref=e['head_scores']+(q[:,None,h:]*full[safe][:,:,h:]).sum(2)+bd[safe].float()
  ferr=float((ref[ci>=0]-e['rerank_scores'][ci>=0]).abs().max());assert ferr<1e-4,(c['config_id'],ferr)
  merged=e['local_scores'].topk(256,1).values
  assert float((merged-e['head_scores']).abs().max())<1e-6
  # Independently enumerate every candidate, including those rejected by CUDA.
  exhaustive=q[:,:h].half().float()@head.float().T+(q@centers.T)[:,labels]+bh.float()[None,:]
  local_values=[];local_ids=[]
  for start,end in zip(offsets[:-1].tolist(),offsets[1:].tolist()):
   if end==start:continue
   vals,rr=exhaustive[:,start:end].topk(min(32,end-start),1)
   local_values.append(vals);local_ids.append(rr+start)
  local_values=torch.cat(local_values,1);local_ids=torch.cat(local_ids,1)
  ref_scores,ref_pos=local_values.topk(256,1);ref_rows=local_ids.gather(1,ref_pos)
  independent_error=float((ref_scores-e['head_scores']).abs().max())
  assert independent_error<1e-5,(c['config_id'],'Independent exhaustive Top-R scores',independent_error)
  if not torch.equal(ref_rows,ci):
   dump(OUT/('INDEPENDENT_MISMATCH_'+c['config_id']+'.json'),dict(
    count=int((ref_rows!=ci).sum()),set_mismatches=int((ref_rows.sort(1).values!=ci.sort(1).values).sum()),
    max_score_error=independent_error,
    rows=(ref_rows!=ci).nonzero()[:20].cpu().tolist(),
    expected=ref_rows[(ref_rows!=ci)].cpu().tolist(),observed=ci[(ref_rows!=ci)].cpu().tolist(),
    expected_scores=exhaustive.gather(1,ref_rows)[ref_rows!=ci].cpu().tolist(),
    observed_reference_scores=exhaustive.gather(1,ci)[ref_rows!=ci].cpu().tolist()))
  assert torch.equal(ref_rows.sort(1).values,ci.sort(1).values),(c['config_id'],'Independent exhaustive Top-R candidate set')
  complete_ref=ref_scores+(q[:,None,h:]*full[ref_rows][:,:,h:]).sum(2)+bd[ref_rows].float()
  ref_final=ref_rows.gather(1,complete_ref.topk(10,1).indices)
  assert torch.equal(ids,ref_final),(c['config_id'],'Independent exhaustive final IDs')
  top=e['rerank_scores'].topk(10,1);expected_ids=ci.gather(1,top.indices)
  assert torch.equal(ids,expected_ids),(c['config_id'],'Final IDs')
  results.append(dict(config_id=c['config_id'],stage1_max_error=err,stage2_max_error=ferr,
   top_R_scores=True,final_ids=True,independent_top_R_candidate_set=True,independent_final_ids=True,
   top_R_order_permutations=int((ref_rows!=ci).sum()),
   independent_top_R_max_error=independent_error,packed_bytes=sum(t['code'].numel() for t in parts if isinstance(t,dict))))
  print('SMOKE',results[-1],flush=True)
 dump(OUT/'SMOKE_INDEPENDENT.json',dict(status='PASS',cases=results,finished=time.time(),gpu_uuid=exclusive()))

if __name__=='__main__':main()
