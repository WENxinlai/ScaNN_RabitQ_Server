from .common import *
from contextlib import contextmanager,nullcontext
import torch,threading
class Recorder:
 def __init__(self):self.items=[]
 @contextmanager
 def phase(self,name):
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);torch.cuda.nvtx.range_push(name);a.record();t=time.perf_counter()
  try:yield
  finally:
   cpu=time.perf_counter()-t;b.record();torch.cuda.nvtx.range_pop();self.items.append((name,a,b,cpu))
 def result(self):
  torch.cuda.synchronize();rows={}
  for n,a,b,cpu in self.items:
   r=rows.setdefault(n,dict(stage=n,gpu_event_s=0.,cpu_submission_s=0.,calls=0));r['gpu_event_s']+=a.elapsed_time(b)/1000;r['cpu_submission_s']+=cpu;r['calls']+=1
  return list(rows.values())
def stage(rec,name):return rec.phase(name) if rec else nullcontext()
class Peak:
 def __enter__(self):
  import pynvml as nv
  self.nv=nv;nv.nvmlInit();self.h=nv.nvmlDeviceGetHandleByUUID(os.environ['CUDA_VISIBLE_DEVICES']);self.stop=threading.Event();self.samples=[]
  def sample():
   while not self.stop.is_set():
    v=next((p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(self.h) if p.pid==os.getpid()),0);self.samples.append([time.time(),int(v)]);self.stop.wait(.01)
  sample_once=next((p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(self.h) if p.pid==os.getpid()),0);self.before=int(sample_once);self.thread=threading.Thread(target=sample);self.thread.start();torch.cuda.reset_peak_memory_stats();self.torch_before=torch.cuda.memory_allocated();return self
 def __exit__(self,*args):self.stop.set();self.thread.join()
 def result(self):
  peak=max([self.before]+[v[1] for v in self.samples]);return dict(nvml_peak_mib=peak/2**20,nvml_before_mib=self.before/2**20,nvml_extra_peak_mib=(peak-self.before)/2**20,torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,torch_before_mib=self.torch_before/2**20,samples=self.samples,interval_ms=10,coverage='NVML process includes native/context/pools; Torch only Torch allocations; 10ms can miss transient peaks')
