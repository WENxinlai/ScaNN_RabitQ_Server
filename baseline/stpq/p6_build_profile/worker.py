from .common import *
configure()
import torch,gc,argparse,traceback
from .data import Inputs,Context,maps,inventory,query,tensor_hashes
from . import stpq,native
from .instrument import Recorder,stage,Peak
from baseline.stpq.p3_template_tradeoff.data import Context as HistoricalContext
def clear():gc.collect();torch.cuda.empty_cache()
def release(out):
 if out and isinstance(out.get('idx'),native.Native):out['idx'].close()
 if out:out.clear()
 clear()
def prepare_A(inp,method):
 if method=='STPQ':
  ctx=Context(inp.x,inp.c,inp.l,inp.p);cols=stpq.parameters(ctx,config(inp.ds));return dict(ctx=ctx,cols=cols)
 mp,z=maps(inp.x);xx=inp.x[mp];ll=inp.l[mp].to(torch.uint32);idx=native.Native(xx,inp.c,ll,prepare=True)
 return dict(mp=mp,zeros=z,xx=xx,idx=idx)
def operation(inp,method,window,prepared=None,rec=None):
 ds=inp.ds;cfg=config(ds);part_time=None
 if method=='STPQ':
  if window=='A':
   ctx=prepared['ctx'];rep=stpq.encode_all(ctx,cfg,prepared['cols'],rec,False);return dict(ctx=ctx,rep=rep,idx=None,partition_times=None)
  if window=='C':
   with stage(rec,'partition_zero_mapping'):
    mp,z=maps(inp.x);xx=inp.x[mp]
   with stage(rec,'native_partition'):
    c,ll,part_time=native.partition(xx,profile=rec is not None);l=torch.zeros(len(inp.x),device='cuda',dtype=torch.long);l[mp]=ll
  else:c,l=inp.c,inp.l
  ctx,rep,idx=stpq.build(inp.x,c,l,ds,rec);return dict(ctx=ctx,rep=rep,idx=idx,partition_times=part_time)
 if window=='A':
  with stage(rec,'native_quantize_only_fused_store'):prepared['idx'].encode(prepared['xx'],inp.c)
  return dict(idx=prepared['idx'],mp=prepared['mp'],zeros=prepared['zeros'],partition_times=None)
 with stage(rec,'zero_mapping_compaction'):
  mp,z=maps(inp.x);xx=inp.x[mp];ll=inp.l[mp].to(torch.uint32) if window=='B' else None
 with stage(rec,'native_postpartition_build' if window=='B' else 'native_full_build'):
  idx=native.Native(xx,inp.c if window=='B' else None,ll)
 return dict(idx=idx,mp=mp,zeros=z,partition_times=None)
def validate(inp,method,window,out,prepared,reference=False):
 ds=inp.ds;cfg=config(ds)
 if method=='STPQ':
  ctx,rep=out['ctx'],out['rep']
  if window=='A':out['idx']=stpq.layout(ctx,cfg,rep,ds)
  idx=out['idx'];iv=inventory(idx);nn=len(ctx.mapping)
  assert len(idx['head'])==nn and idx['head'].shape[1]==cfg['dims'][0]
  assert idx['mid'].shape==(nn,cfg['dims'][1]) and idx['far'].shape==(nn,cfg['dims'][2]//2)
  assert int(ctx.offsets[-1])==nn and bool((ctx.offsets[1:]>=ctx.offsets[:-1]).all())
  assert bool(torch.isfinite(idx['scale_mid']).all()) and bool(torch.isfinite(idx['scale_far']).all())
  ids=query(idx,inp.q,ds);assert bool(((ids>=0)&(ids<len(inp.x))).all())
  eq=None
  if reference:
   ctx.prepare_cr();old=HistoricalContext.materialize(ctx,cfg);ref=ctx.index(cfg,old,2 if ds=='GIST' else 0,'production_a' if ds in ['GIST','COHERE'] else 'packed')
   eq=tensor_hashes(idx)==tensor_hashes(ref);assert eq,'Measurement copy differs from unchanged representation'
   assert torch.equal(ids,query(ref,inp.q,ds));del old,ref
  return dict(status='PASS',resident_bytes=sum(iv.values()),inventory=iv,ids_sha256=ah(ids.cpu().numpy()),equivalent_unchanged_path=eq,centers_sha=ah(ctx.c.cpu().numpy()),labels_sha=ah(ctx.labels.cpu().numpy()),pca_sha=ah(ctx.p.cpu().numpy()),zero_rows=len(ctx.zeros),original_id_range=True)
 idx=out['idx'];mp,z=out['mp'],out['zeros']
 if window=='A':idx.finish()
 iv=idx.inventory();rb=sum(v['bytes'] for v in iv if v['kind']=='index')+mp.numel()*8+z.numel()*8
 ids=native.query(idx,inp.q,mp,z,BUDGET[ds][0]);assert bool(((ids>=0)&(ids<len(inp.x))).all());labels=idx.labels().long();assert bool(((labels>=0)&(labels<2000)).all())
 eq=None
 if window in ['A','B']:
  assert torch.equal(labels,inp.l[mp])
  if reference:
   from baseline.stpq.fixed_cuvs_partition.native import Native as Old
   old=Old(inp.x[mp],2000,False,inp.c,inp.l[mp].to(torch.uint32));oldids=native.query(old,inp.q,mp,z,BUDGET[ds][0]);eq=torch.equal(ids,oldids);assert eq,'Native split/new adapter differs from original build';old.close()
 return dict(status='PASS',resident_bytes=rb,inventory=iv,ids_sha256=ah(ids.cpu().numpy()),equivalent_unchanged_path=eq,labels_sha=ah(labels.cpu().numpy()),zero_rows=len(z),original_id_range=True)
def run(ds,kind):
 assert read(OUT/'APPROVAL.json')['formal_timing_approved'];exclusive();inp=Inputs(ds);root=OUT/ds;root.mkdir(exist_ok=True)
 dump(root/('ENVIRONMENT_'+kind+'.json'),dict(gpu_uuid=exclusive(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),pid=os.getpid(),kind=kind,time=time.time(),clocks=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,clocks.sm,clocks.mem,pstate,temperature.gpu','--format=csv'],text=True)))
 if kind=='formal':
  rows=read(root/'RAW_TIMINGS.json') if (root/'RAW_TIMINGS.json').exists() else []
  failures=read(root/'FAILURES.json') if (root/'FAILURES.json').exists() else []
  for window in ['A','B','C']:
   for trial in range(-1,5):
    for order,method in enumerate(['STPQ','cuVS individual'] if trial%2==0 else ['cuVS individual','STPQ']):
     if any(r['window']==window and r['trial']==trial and r['method']==method and r['status']=='PASS' for r in rows):continue
     exclusive();clear();out=None;prepared=None
     try:
      if window=='A':prepared=prepare_A(inp,method)
      start=sync();out=operation(inp,method,window,prepared);seconds=sync()-start;exclusive()
      audit=validate(inp,method,window,out,prepared,reference=trial==-1)
      row=dict(dataset=ds,method=method,window=window,trial=trial,order=order,seconds=seconds,vectors_per_second=len(inp.x)/seconds,gpu_uuid=exclusive(),time=time.time(),status='PASS',**{k:v for k,v in audit.items() if k!='status'})
      rows.append(row);dump(root/'RAW_TIMINGS.json',rows);print(ds,window,trial,method,seconds,flush=True)
     except Exception as e:
      failures.append(dict(window=window,trial=trial,method=method,error=repr(e),traceback=traceback.format_exc()));dump(root/'FAILURES.json',failures);print('FAIL',ds,window,trial,method,repr(e),flush=True)
      # Invalid formal samples never enter ratios. Continue independent windows.
      if trial==-1:break
     finally:
      if prepared and not out and 'idx' in prepared:prepared['idx'].close()
      release(out);prepared=None;clear()
  dump(root/'FORMAL_COMPLETE.json',dict(status='PASS' if len(rows)==36 else 'PARTIAL',samples=len(rows),expected=36,failures=failures,finished=time.time()))
 else:
  rows=read(root/'PROFILE_STAGES.json') if (root/'PROFILE_STAGES.json').exists() else []
  for window in ['A','B','C']:
   for method in ['STPQ','cuVS individual']:
    if any(r['window']==window and r['method']==method for r in rows):continue
    exclusive();clear();rec=Recorder();prepared=prepare_A(inp,method) if window=='A' else None
    with Peak() as peak:
     t=sync();out=operation(inp,method,window,prepared,rec);elapsed=sync()-t
    stages=rec.result();audit=validate(inp,method,window,out,prepared)
    row=dict(dataset=ds,method=method,window=window,seconds=elapsed,stages=stages,partition_times=out['partition_times'],memory=peak.result(),audit=audit,time=time.time(),gpu_uuid=exclusive());rows.append(row);dump(root/'PROFILE_STAGES.json',rows);release(out);prepared=None;clear()
  dump(root/'PROFILE_COMPLETE.json',dict(status='PASS',records=len(rows)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--kind',default='formal',choices=['formal','profile']);a=p.parse_args();run(a.dataset,a.kind)
