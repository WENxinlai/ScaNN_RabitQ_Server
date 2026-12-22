"""Five paired fresh calibrate/build repetitions, isolated from validation cost."""
from .common import *
from .data import Context
from .calibrate import scan
from .execution import build,clear,exclusive,inventory
import argparse,torch,threading
class Peak:
 def __enter__(self):
  import pynvml as nv
  self.nv=nv;nv.nvmlInit();self.handle=nv.nvmlDeviceGetHandleByUUID(os.environ['CUDA_VISIBLE_DEVICES']);self.stop=threading.Event();self.samples=[]
  def sample():
   while not self.stop.is_set():
    procs=nv.nvmlDeviceGetComputeRunningProcesses(self.handle);v=next((p.usedGpuMemory for p in procs if p.pid==os.getpid()),0);self.samples.append([time.time(),int(v)]);self.stop.wait(.01)
  self.thread=threading.Thread(target=sample);self.thread.start();return self
 def __exit__(self,*args):self.stop.set();self.thread.join()
 @property
 def peak(self):return max((v[1] for v in self.samples),default=0)
def fingerprint(idx):
 return {k:ah(v.cpu().numpy()) for k,v in idx.items() if isinstance(v,torch.Tensor)}
@torch.no_grad()
def main():
 a=argparse.ArgumentParser();a.add_argument('--dataset',required=True);args=a.parse_args();configure();approval();ds=args.dataset;exclusive()
 ctx=Context(ds,selector=True);selection=read(OUT/ds/'selection/SELECTION_LOCK.json');configs={v['selected']['config_id']:v['selected'] for v in selection['decisions'].values() if v['selected']}
 root=OUT/ds/'cost';root.mkdir(parents=True,exist_ok=True);rows=read(root/'TRIALS.json') if (root/'TRIALS.json').exists() else []
 # Cache state is identical for all runs; scratch heads/indices are never reused.
 if not configs:
  for trial in range(-1,5):
   if any(x['trial']==trial for x in rows):continue
   exclusive();result=scan(ctx);rows.append(dict(trial=trial,path='auto_reject',total_s=result['total_s'],calibration_s=result['total_s'],times=result['times'],torch_peak_allocated_mib=result['torch_peak_allocated_mib']));dump(root/'TRIALS.json',rows)
  dump(root/'COMPLETE.json',dict(status='PASS',build_status='NOT_APPLICABLE_REJECT',full_encoding_count=0));return
 for c in configs.values():
  for trial in range(-1,5):
   order=['manual','automatic'] if trial%2==0 else ['automatic','manual']
   hashes={}
   for kind in order:
    if any(v['trial']==trial and v.get('config_id')==c['config_id'] and v['path']==kind for v in rows):continue
    exclusive();ctx.cr=None;clear();torch.cuda.reset_peak_memory_stats()
    with Peak() as peak:
     t=sync_time();cal=None
     if kind=='automatic':
      cal=scan(ctx);start_dec=sync_time()
      choices={str(cap):decide(ctx.meta,cal['coverage'],ctx.meta['cap_bytes']*cap//100) for cap in [100,120]}
      assert any(v['selected'] and v['selected']['dims']==c['dims'] for v in choices.values()),'Fresh repeat changed locked decision'
      cal['times']['budget_decision_s']=sync_time()-start_dec
     rep,idx,build_s=build(ctx,c);elapsed=sync_time()-t
    hashes[kind]=fingerprint(idx)
    rows.append(dict(config_id=c['config_id'],trial=trial,path=kind,total_s=elapsed,build_s=build_s,calibration_s=0 if cal is None else cal['total_s'],times=None if cal is None else cal['times'],torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,nvml_peak_mib=peak.peak/2**20,nvml_samples=peak.samples,full_encoding_count=1,inventory=inventory(idx)))
    dump(root/'TRIALS.json',rows);del rep,idx;ctx.cr=None;clear()
   if len(hashes)==2:assert hashes['manual']==hashes['automatic'],'Identical cut produced different content'
 # Partition generation is an independent preparation diagnostic. The available
 # native exporter also builds fast RaBitQ; report this inclusive cost explicitly.
 from baseline.stpq.fixed_cuvs_partition.native import Native
 preparation=[]
 for trial in range(-1,5):
  exclusive();t=sync_time();obj=Native(ctx.x[ctx.mapping],2000,True,export=True);c=obj.export_centers;l=obj.export_labels.long();native_export_s=sync_time()-t
  t=sync_time();sample=np.random.default_rng(100).choice(len(ctx.mapping),100000,replace=False);ids=ctx.mapping[torch.as_tensor(sample,device='cuda')]
  z=(ctx.x[ids]-c[l[torch.as_tensor(sample,device='cuda')]]).double();cov=z.T@z/len(z);ev,p=torch.linalg.eigh(cov);p=p.flip(1).float();pca_s=sync_time()-t
  preparation.append(dict(trial=trial,native_partition_and_fast_export_build_s=native_export_s,pca_fit_s=pca_s,includes_unavoidable_native_fast_quantization=True,isolated_partition_only_s=None,reason='Read-only native export API includes native fast encoding; not reported as pure partition time'))
  obj.close();del obj,c,l,z,cov,p;clear()
 dump(root/'PREPARATION_COST.json',preparation)
 csv_write(root/'BUILD_COST.csv',[{k:v for k,v in r.items() if k not in ['times','nvml_samples','inventory']} for r in rows])
 dump(root/'COMPLETE.json',dict(status='PASS',formal_repetitions=5,warmup=1,configurations=list(configs),manual_auto_content_equal=True,pure_partition_time='UNAVAILABLE_WITH_READ_ONLY_EXPORT_API',cached_preparation=True,query_or_gt_reads=0))
 print('COST DONE',ds,flush=True)
if __name__=='__main__':main()
