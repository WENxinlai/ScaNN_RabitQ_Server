"""Untimed native allocation inventory and observed NVML query peaks."""
from .common import *
from .data import data_dir,load_arrays,gpu
from .bench import exclusive
from baseline.stpq.fixed_cuvs_partition.native import Native
import torch,sys,gc,threading

@torch.no_grad()
def main():
 ds=sys.argv[1];configure();lock();exclusive();x,q=load_arrays(ds);z=np.load(data_dir(ds)/'partition.npz');c=gpu(z['centers']);labels=gpu(z['labels']).long();mapping=torch.where(x.square().sum(1)>0)[0];zeros=torch.where(x.square().sum(1)==0)[0]
 obj=Native(x[mapping],2000,False,c,labels[mapping].to(torch.uint32));del x,c,labels;gc.collect();torch.cuda.empty_cache()
 import pynvml as nv
 nv.nvmlInit();handle=nv.nvmlDeviceGetHandleByUUID(exclusive())
 def process_mib():
  found=[p.usedGpuMemory/2**20 for p in nv.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid==os.getpid()];return found[0] if found else 0.
 rows=[]
 for tc in TCS:
  exclusive();before=obj.inventory();torch.cuda.synchronize();nv_before=process_mib();samples=[];stop=threading.Event()
  def poll():
   while not stop.is_set():samples.append(process_mib());stop.wait(.001)
  thread=threading.Thread(target=poll);thread.start();torch.cuda.reset_peak_memory_stats();tb=torch.cuda.memory_allocated()
  for _ in range(5):obj.search(q,tc);torch.cuda.synchronize()
  samples.append(process_mib());stop.set();thread.join();after=obj.inventory()
  index=sum(r['bytes'] for r in after if r['kind']=='index')+mapping.numel()*8+zeros.numel()*8;workspace=sum(r['bytes'] for r in after if r['kind']!='index')
  rows.append(dict(top_c=tc,index_bytes=index,retained_workspace_bytes=workspace,all_retained_native_bytes=index+workspace,nvml_baseline_mib=nv_before,nvml_observed_peak_mib=max(samples),nvml_observed_extra_mib=max(samples)-nv_before,nvml_samples=len(samples),sampling_ms=1,torch_extra_peak_bytes=torch.cuda.max_memory_allocated()-tb,inventory_before=before,inventory_after=after,gpu_uuid=exclusive(),no_qps=True))
 obj.close();dump(OUT/ds/'NATIVE_QUERY_MEMORY.json',dict(rows=rows,note='Independent process, no competing indices or FP32 base after build. NVML polling observes allocator-reserved process memory; sampling is not an exact instantaneous allocation peak. Inventory includes every native retained workspace. No timing/QPS reported.'))
 print('NATIVE MEMORY COMPLETE',ds,flush=True)
if __name__=='__main__':main()
