import gc
import torch
from .common import *
from .data import Context
from .calibration import errors
@torch.no_grad()
def run():
 configure();lock();ctx=Context('LAION');ctx.test();arrays={}
 for name,bits,dims in [('B2',[9,7],[256,256]),('B3',[10,8,7],[128,128,256]),('B4',[9,9,7],[128,128,256]),('Uniform',[8,8,8],[128,128,256])]:
  rep=ctx.materialize(cfg(bits,dims));arrays[name]=errors(ctx,rep,ctx.q,ctx.pairs['gt']);del rep;gc.collect();torch.cuda.empty_cache()
 dest=OUT/'p1_4';np.savez_compressed(dest/'NEIGHBOR_MSE_PER_QUERY.npz',**arrays);result={}
 for a in arrays:
  for b in arrays:
   if a<=b:continue
   rng=np.random.default_rng(100);delta=[];ratio=[]
   for _ in range(2000):
    ix=rng.integers(0,len(ctx.q),len(ctx.q));x=np.sqrt(arrays[a][ix].mean());y=np.sqrt(arrays[b][ix].mean());delta.append(x-y);ratio.append(x/y)
   result[a+'_vs_'+b]=dict(rmse_a=float(np.sqrt(arrays[a].mean())),rmse_b=float(np.sqrt(arrays[b].mean())),difference_ci95=np.quantile(delta,[.025,.975]).tolist(),ratio_ci95=np.quantile(ratio,[.025,.975]).tolist(),resampling_unit='query',repetitions=2000,seed=100)
 dump(dest/'RMSE_PAIRED_CI.json',result)
if __name__=='__main__':run()
