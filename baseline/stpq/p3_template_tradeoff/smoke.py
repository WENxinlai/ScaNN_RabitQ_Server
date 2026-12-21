"""All real shapes, empty clusters, partial candidate/query tiles, R=256."""
from .protocol import *
from .data import gpu,inventory
from .api import search
from .bench import exclusive
from baseline.stpq.equal_bit_p06.codec import pack,unpack
import torch

@torch.no_grad()
def main():
 configure();lock();exclusive();results=[];torch.manual_seed(100)
 for c in lock()['configs']:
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
  top=e['rerank_scores'].topk(10,1);expected_ids=ci.gather(1,top.indices)
  assert torch.equal(ids,expected_ids),(c['config_id'],'Final IDs')
  results.append(dict(config_id=c['config_id'],stage1_max_error=err,stage2_max_error=ferr,
   top_R_scores=True,final_ids=True,packed_bytes=sum(t['code'].numel() for t in parts if isinstance(t,dict))))
  print('SMOKE',results[-1],flush=True)
 dump(OUT/'SMOKE.json',dict(status='PASS',cases=results,finished=time.time(),gpu_uuid=exclusive()))

if __name__=='__main__':main()
