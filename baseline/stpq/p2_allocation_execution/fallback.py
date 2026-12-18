"""Compact group32 Uniform8, full96D transient FP16 scan. No FP32-base rerank."""
from functools import lru_cache
from .engine import *
from .api import extension
from baseline.query_kernels.routing import prepare
from torch.utils.cpp_extension import load

@lru_cache(None)
def ext():return load(name='stpq_p2_lowdim_zero',sources=[str(HERE/'cuda'/n) for n in ['zero_bindings.cpp','fused_fp16_zero.cu']],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false'],verbose=True)

@torch.no_grad()
def search_group(idx,q,tc,r,lk,details=False):
 qr=(q@idx['p']).contiguous();qh=qr.half();h=((idx['codes'].float().reshape(-1,3,32)-127.5)*idx['scales'][:,:,None]).reshape(-1,96).half().contiguous()
 cl,vals=ours.route(idx['centers'],idx['center_norms'],q,tc);qi,ra,ptr,_,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(idx['centers']))
 scores,rows=extension('fp16').stage1(h,qh,idx['offsets'],qi,ra,ptr,cs,idx['beta_head'],tc,lk,True,torch.empty(0,device='cuda',dtype=torch.int32))
 empty=torch.empty((len(h),0),device='cuda',dtype=torch.uint8);scale=idx['scales'][:,0].contiguous()
 ids,out,ci,hs,fs=ext().fused(scores,rows,empty,empty,scale,scale,qr,h,idx['beta_head'],idx['beta_total'],idx['originals'],lk,r,2,details)
 return ours.merge_zero(ids,out,idx['mapping'],idx['zeros'],q),dict(candidates=ci,final_scores=fs,qr=qr,head=h)

@torch.no_grad()
def run(ds='DEEP'):
 configure();lock();exclusive();dest=OUT/'p2_4/DEEP/group32_fallback';dest.mkdir(parents=True,exist_ok=True);ctx=Context(ds);ctx.test();est,cap,_=native(ctx);nr=native_rmse(ctx,est,ctx.q,ctx.pairs['gt']);del est;clear();c=cfg([8,8,8],[32,32,32]);c.update(active_segments=3,stage1_dim=96)
 rep=ctx.materialize(c);o=ctx.order;idx=dict(codes=torch.cat([v['code'] for v in rep['reps']],1)[o].contiguous(),scales=torch.stack([v['scale'] for v in rep['reps']],1)[o].contiguous(),p=rep['p'],centers=ctx.c,center_norms=ctx.c.square().sum(1),offsets=ctx.offsets,originals=o.int(),mapping=ctx.mapping,zeros=ctx.zeros,beta_head=rep['bh'][o].contiguous(),beta_total=rep['bt'][o].contiguous())
 met=metrics(ctx,rep,ctx.q,ctx.pairs);single=cfg([8],[96]);srep,sidx,smode,_=build(ctx,single);smet=metrics(ctx,srep,ctx.q,ctx.pairs);fp,_=full_index(ctx)
 # Audit the extra zero-tail kernel against the actual rounded temporary head representation.
 ids,ex=search_group(idx,ctx.q[:19],64,128,128,True);ci=ex['candidates'].long();valid=ci>=0;safe=ci.clamp_min(0);h=ex['head'][safe].float();lab=ctx.lenc[o[safe]]
 expected=(ex['qr'][:,None,:]*h).sum(2)+(ctx.q[:19,None,:]*ctx.c[lab]).sum(2)+idx['beta_total'][safe].float();err=float((expected[valid]-ex['final_scores'][valid]).abs().max());assert err<1e-4
 dump(dest/'SMOKE.json',dict(status='PASS',max_score_error=err,zero_tail=True,decoded_head_is_transient=True))
 resident=sum(inventory(idx).values());quality=dict(**c,**met,resident_bytes=resident,average_bits=8.,inventory=inventory(idx),neighbor_ratio=met['neighbor_rmse']/nr);dump(dest/'REPRESENTATION.json',quality);single_quality=dict(**single,**smet,resident_bytes=sum(inventory(sidx).values()),average_bits=8.,inventory=inventory(sidx));rows=[];perquery={}
 del ex,rep,srep;clear()
 for tc in [32,64,96,128]:
  for r in [64,128]:
   funcs={'Uniform8 group32':lambda q:search_group(idx,q,tc,r,128)[0],'Uniform8 single':lambda q:search(sidx,q,tc,r,128,smode)[0]}
   res=interleave(funcs,ctx.q,ctx.gt,dest/f'tc{tc}_r{r}');refhits=hit_counts(full_search(fp,ctx.q,tc).cpu().numpy(),ctx.gt);ref=float(refhits.mean()/10);perquery[f'fp16_tc{tc}']=refhits
   for v in res:
    # Separate memory probe runs even when all timing groups were resumed.
    exclusive();torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();probe=funcs[v['name']](ctx.q);torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()/2**20;extra=peak-before/2**20;perquery[f'{v["name"]}_tc{tc}_r{r}']=hit_counts(probe.cpu().numpy(),ctx.gt);del probe
    row=dict(**(quality if v['name']=='Uniform8 group32' else single_quality),**v,top_c=tc,R=r,query_process_peak_mib=peak,query_incremental_peak_mib=extra,memory_scope='Independent untimed query probe; process includes both indexes and reference buffers')
    row.update(gates(row,ref,cap,nr));rows.append(row)
   write_csv(dest/'RESULTS.csv',rows);dump(dest/'RESULTS.json',rows);np.savez_compressed(dest/'PER_QUERY_HITS.npz',**perquery)
 dump(dest/'COMPLETE.json',dict(status='PASS',points=len(rows),finished=time.time(),original_dual_template_score_unchanged=True))
