"""Main selector: no quantized candidates, query files or global ground truth."""
from .common import *
import torch, argparse, sys
from functools import lru_cache
from .data import Context,gpu
from baseline.stpq.fixed_cuvs_partition.ours import route
from baseline.query_kernels.routing import prepare
from baseline.stpq.equal_bit_offline.evaluate import topk
@lru_cache(None)
def extension():
 from torch.utils.cpp_extension import load
 return load(name='stpq_p5_shared_prefix',sources=[str(CODE/'bindings.cpp'),str(CODE/'prefix.cu')],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false','--ptxas-options=-v'],verbose=True)
def merge(scores,rows,originals,r):
 valid=rows>=0;ids=originals[rows.clamp_min(0).long()]
 bits=scores.contiguous().view(torch.int32).long()&0xffffffff
 ordered=torch.where((bits&0x80000000)!=0,(~bits)&0xffffffff,bits^0x80000000)
 high=(ordered^0x80000000).to(torch.int32).long()
 keys=(high<<32)|(0xffffffff-ids);keys.masked_fill_(~valid,torch.iinfo(torch.int64).min)
 at=keys.topk(r,dim=-1,sorted=True).indices;rr=rows.gather(-1,at)
 return ids.gather(-1,at).masked_fill(rr<0,-1),rr
def samples(ctx,n,seed):
 # Fixed max sample count makes all sample-size comparisons nested.
 seq=np.random.default_rng(seed).choice(len(ctx.mapping),512,replace=False)[:n]
 return ctx.mapping[gpu(seq).long()]
@torch.no_grad()
def representation(ctx,clusters):
 """Temporary probe-union FP16 prefixes; no 8/4-bit quantization or full index."""
 hmax=min(256,ctx.d-64)//32*32;nh=hmax//32;n=len(ctx.mapping)
 visited=torch.zeros(len(ctx.c),dtype=torch.bool,device='cuda');visited[clusters.flatten()]=True
 active=torch.where(visited[ctx.lenc[ctx.order]])[0]
 head=torch.zeros((n,hmax),device='cuda',dtype=torch.float16);beta=torch.zeros((nh,n),device='cuda',dtype=torch.float16)
 cp=ctx.c.double()@ctx.p[:,:hmax].double()
 for st in range(0,len(active),16384):
  physical=active[st:st+16384];ids=ctx.originals[physical];c=ctx.c[ctx.labels[ids]];res=ctx.x[ids]-c
  hd=(res@ctx.p[:,:hmax]).half();head[physical]=hd
  cr=(c.double()*res.double()).sum(1)
  products=cp[ctx.labels[ids]]*hd.double()
  for j in range(nh):beta[j,physical]=(cr-products[:,:32*(j+1)].sum(1)).half()
 return head,beta,len(active)
@torch.no_grad()
def probe_gt(ctx,q,exclude,cl):
 ranks=np.zeros((len(ctx.c),len(q)),dtype=bool);routes=cl.cpu().numpy()
 for i in range(len(q)):ranks[routes[i],i]=True
 best_s=torch.full((len(q),10),-torch.inf,device='cuda');best_i=torch.full((len(q),10),-1,device='cuda',dtype=torch.long)
 work=0;off=ctx.offset_cpu
 for cid in range(len(ctx.c)):
  qi=np.flatnonzero(ranks[cid]);lo,hi=off[cid:cid+2]
  if not len(qi):continue
  qt=gpu(qi).long()
  for st in range(lo,hi,8192):
   ids=ctx.originals[st:min(st+8192,hi)];s=q[qt]@ctx.x[ids].T
   s.masked_fill_(ids[None]==exclude[qt,None],-torch.inf);work+=len(qi)*len(ids)
   bs,bi=topk(torch.cat((best_s[qt],s),1),torch.cat((best_i[qt],ids[None].expand(len(qi),-1)),1),10)
   best_s[qt]=bs;best_i[qt]=bi
  if len(ctx.zeros):
   zeros=ctx.zeros[ctx.labels[ctx.zeros]==cid]
   if len(zeros):
    bs,bi=topk(torch.cat((best_s[qt],torch.zeros((len(qi),len(zeros)),device='cuda')),1),torch.cat((best_i[qt],zeros[None].expand(len(qi),-1)),1),10);best_s[qt]=bs;best_i[qt]=bi
 return best_i,work
@torch.no_grad()
def scan(ctx,n=256,seed=100,tc=64,r=128,keep=False):
 torch.cuda.reset_peak_memory_stats();start=sync_time();times={};t=start
 ids=samples(ctx,n,seed);q=ctx.x[ids].contiguous();times['sampling_s']=sync_time()-t;t=sync_time()
 cl,vals=route(ctx.c,ctx.c.square().sum(1),q,tc)
 qi,ra,ptr,_,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(ctx.c))
 times['routing_s']=sync_time()-t;t=sync_time()
 gt,work=probe_gt(ctx,q,ids,cl);times['probe_exact_gt_s']=sync_time()-t;t=sync_time()
 head,beta,union=representation(ctx,cl);qh=(q@ctx.p)[:,:head.shape[1]].half().contiguous()
 exclude=ctx.sorted_inverse[ctx.inverse[ids]].int().contiguous();times['prefix_projection_bias_s']=sync_time()-t;t=sync_time()
 scores,rows=extension().prefix_scan(head,qh,ctx.offsets,qi,ra,ptr,cs,beta,tc,LK[ctx.ds],exclude)
 times['shared_prefix_scan_s']=sync_time()-t;t=sync_time()
 ci,rr=merge(scores,rows,ctx.originals,r)
 hits=(ci[:,:,:,None]==gt[None,:,None,:]).any(2).sum(2)
 times['top_r_s']=sync_time()-t;t=sync_time()
 hvalues=hits.cpu().numpy();coverage={str((j+1)*32):float(v.mean()/10) for j,v in enumerate(hvalues)}
 sample=ids.cpu().numpy();cand=ci.cpu().numpy() if keep else None;gt_cpu=gt.cpu().numpy() if keep else None
 times['result_transfer_s']=sync_time()-t
 result=dict(dataset=ctx.ds,n=n,seed=seed,top_c=tc,R=r,local_k=LK[ctx.ds],coverage=coverage,sample_ids=sample.tolist(),sample_ids_hash=ah(sample),times=times,total_s=sync_time()-start,torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,probe_pairs=work,probe_union_rows=union,prefix_dimensions=head.shape[1],full_reference_fmas=work*ctx.d,prefix_fmas=work*head.shape[1],formal_queries_opened=False)
 if keep:return result,dict(q=q,ids=ids,cl=cl,gt=gt_cpu,candidates=cand,head=head,beta=beta,qh=qh,exclude=exclude,prepared=(qi,ra,ptr,cs))
 return result
def guard(ctx,events):
 allowed={str(Path(v).resolve()) for k,v in ctx.inp.items() if k in ['base','partition','pca','base_ids']}
 def audit(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes)):return
  p=str(Path(os.fsdecode(args[0])).absolute());mode=args[1]
  if p.startswith(str(OUT)) or p.startswith(str(CACHE)):return
  if p.startswith(str(ROOT/'V100')):raise PermissionError('Selector cannot read historical results: '+p)
  if p.startswith(str(ROOT)) and Path(p).suffix in ['.npy','.npz','.pt','.fvecs','.fbin']:
   assert p in allowed,'Selector denied data file '+p
   events.append(dict(path=p,time=time.time(),mode=str(mode)))
 sys.addaudithook(audit)
def main():
 a=argparse.ArgumentParser();a.add_argument('--dataset',required=True);args=a.parse_args();configure();extension()
 ds=args.dataset;ctx=Context(ds,selector=True);events=[];guard(ctx,events);dest=OUT/ds/'selection';dest.mkdir(parents=True,exist_ok=True)
 if (dest/'SELECTION_LOCK.json').exists():print('Already locked',ds,flush=True);return
 # Initialization/JIT smoke is separate from measured fresh calibration.
 result,kept=scan(ctx,keep=True)
 t=sync_time();decisions={str(percent):decide(ctx.meta,result['coverage'],ctx.meta['cap_bytes']*percent//100) for percent in [100,120]};result['times']['budget_decision_s']=sync_time()-t
 selection=dict(dataset=ds,time=time.time(),selector_inputs_sha256=sha(OUT/'SELECTOR_INPUTS.json'),main=result,decisions=decisions,code_sha256={p.name:sha(p) for p in CODE.iterdir() if p.suffix in ['.py','.cu','.cpp']})
 dump(dest/'SELECTION_LOCK.json',selection);(dest/'SELECTION_LOCK.sha256').write_text(sha(dest/'SELECTION_LOCK.json')+'\n')
 np.savez_compressed(dest/'MAIN_CANDIDATES.npz',sample_ids=np.array(result['sample_ids']),probe_gt=kept['gt'],candidates=kept['candidates'])
 dump(dest/'FILE_ACCESS_AUDIT.json',dict(base_reads=ctx.access,guard_events=events,formal_query_reads=0,formal_gt_reads=0,historical_results_reads=0,selection_time=selection['time']))
 print(ds,decisions,flush=True)
if __name__=='__main__':main()
