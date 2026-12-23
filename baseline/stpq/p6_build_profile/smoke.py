from .common import *
configure()
import torch
from .data import Inputs,tensor_hashes
from .worker import prepare_A,operation,validate,release
from .instrument import Recorder
from baseline.stpq.equal_bit_p06.codec import pack,unpack,encode
from .stpq import profiled_encode
def main():
 exclusive();checks=[]
 for b in [4,8]:
  for d in [1,7,32,64,352]:
   u=torch.randint(1<<b,(7,d),device='cuda',dtype=torch.int16);assert torch.equal(u,unpack(pack(u,b),b,d))
   x=torch.randn(73,d,device='cuda');a=encode(x,b)[0];r=Recorder();v=profiled_encode(x,b,r)
   assert torch.equal(a['code'],v['code']) and torch.equal(a['scale'],v['scale']);checks.append(dict(bits=b,d=d,equal=True))
 inp=Inputs('DEEP256')
 for method in ['STPQ','cuVS individual']:
  p=prepare_A(inp,method);out=operation(inp,method,'A',p);result=validate(inp,method,'A',out,p,reference=True);checks.append(dict(method=method,audit=result));release(out);p=None
 dump(OUT/'SMOKE_TEST.json',dict(status='PASS',checks=checks,time=time.time()));print('SMOKE PASS',flush=True)
if __name__=='__main__':main()
