import gc,sys
import torch
from torch.utils.cpp_extension import load
from .common import *
from .data import Context
from .bench import exclusive
@torch.no_grad()
def run(ds):
 configure();lock();exclusive();ctx=Context(ds);ext=load(name='stpq_p1_decode_diagnostic',sources=[str(HERE/'cuda/decode.cu')],extra_cuda_cflags=['-O3','--fmad=false'],verbose=True);rows=[]
 for name,bits,dims in FORMAL[ds]:
  if bits[0]==16 or name=='B4':continue
  c=cfg(bits,dims,name);rep=ctx.materialize(c);idx=ctx.index(c,rep)
  def call():return ext.decode(idx['code0'],idx['mid'],idx['scale0'],idx['scale_mid'],idx['d0'],idx['dh'],idx['b0'],idx['b1'])
  h=call();assert torch.equal(h,rep['head'][ctx.order]);values=[]
  for _ in range(2):call()
  for _ in range(10):
   exclusive();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();call();b.record();b.synchronize();values.append(a.elapsed_time(b))
  rows.append(dict(config_id=name,bits=bits,dims=dims,full_index_decode_ms=float(np.median(values)),samples_ms=values,decoded_rows=len(h),decoded_dimensions=h.shape[1],bitwise_equal_fp16=True,scope='Standalone full-index decode into global FP16 memory. Not fused Stage-1 unpack latency; not used in formal queries.'))
  del rep,idx,h;gc.collect();torch.cuda.empty_cache()
 dump(OUT/'diagnostics'/ds/'STANDALONE_DECODE.json',rows)
if __name__=='__main__':run(sys.argv[1])
