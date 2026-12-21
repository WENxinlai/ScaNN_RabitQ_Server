"""Independent main-point NVML sampling; not a QPS benchmark."""
from .engine import *
from baseline.stpq.fixed_cuvs_partition.native import Native
import threading

@torch.no_grad()
def main():
 configure();spec=lock();ds=spec['dataset'];exclusive();ctx=Context(ds);ctx.test();tc,r,lk=BUDGET[ds]
 import pynvml as nv
 nv.nvmlInit();handle=nv.nvmlDeviceGetHandleByUUID(os.environ['CUDA_VISIBLE_DEVICES'])
 def own():return sum(p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid==os.getpid())
 from .api import extension
 extension('packed');extension('fp16');ours.cuda_v2.extension()
 rows=[]
 for c in spec['configs']+[dict(config_id='Full FP16'),dict(config_id='cuVS individual')]:
  name=c['config_id'];obj=None
  if name=='Full FP16':idx,_=full_index(ctx);fn=lambda:full_search(idx,ctx.q,tc);resident=sum(inventory(idx).values())
  elif name=='cuVS individual':
   obj=Native(ctx.x[ctx.mapping],len(ctx.c),False,ctx.c,ctx.lenc.to(torch.uint32));ii=obj.inventory()
   resident=sum(x['bytes'] for x in ii if x['kind']=='index')+ctx.mapping.numel()*8+ctx.zeros.numel()*8
   fn=lambda:obj.search(ctx.q,tc)[0]
  else:
   rep=ctx.materialize(c);idx=ctx.index(c,rep,0,'production_b' if ds=='LAION' and name=='B3' else 'packed');del rep
   if idx['backend']=='production_b':
    from baseline.stpq.decoupled_sc_v3.api import extension as prod_extension
    prod_extension()
   resident=sum(inventory(idx).values());fn=lambda:search(idx,ctx.q,tc,r,lk,0)[0]
  clear();torch.cuda.synchronize();baseline=own();active=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
  samples=[];stop=threading.Event()
  def sample():
   while not stop.wait(.001):samples.append((time.time(),own()))
  thread=threading.Thread(target=sample,daemon=True);thread.start()
  for _ in range(5):fn()
  torch.cuda.synchronize();samples.append((time.time(),own()));stop.set();thread.join()
  peak=max([baseline]+[b for _,b in samples]);after=own()
  row=dict(config_id=name,resident_bytes=resident,top_c=tc,R=r,local_k=lk,
   nvml_baseline_process_bytes=baseline,nvml_sampled_peak_bytes=peak,nvml_additional_query_bytes=peak-baseline,
   nvml_retained_after_query_bytes=max(0,after-baseline),torch_query_extra_active_peak_bytes=torch.cuda.max_memory_allocated()-active,
   sample_count=len(samples),sample_interval_requested_ms=1,
   maximum_sample_gap_ms=max([1000*(b[0]-a[0]) for a,b in zip(samples,samples[1:])],default=None),
   caveat='Sampled process-memory lower bound; includes first-query allocations/lazy module residency, excludes compiled JIT. Torch excludes native non-Torch allocations.',gpu_uuid=exclusive())
  if obj:row['native_retained_build_workspace_bytes']=sum(x['bytes'] for x in ii if x['kind']!='index')
  rows.append(row);dump(OUT/'PROCESS_QUERY_MEMORY.json',rows);write_csv(OUT/'PROCESS_QUERY_MEMORY.csv',rows)
  dump(OUT/'memory_samples'/(name.replace(' ','_')+'.json'),samples)
  if obj:obj.close()
  else:del idx
  del fn;clear();print('PROCESS MEMORY',name,peak-baseline,flush=True)
 dump(OUT/'PROCESS_MEMORY_COMPLETE.json',dict(configs=len(rows),finished=time.time(),gpu_uuid=exclusive()))

if __name__=='__main__':main()
