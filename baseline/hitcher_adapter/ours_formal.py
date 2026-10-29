"""Current T2I production query, timed host-to-host against the fixed P0 index."""
import argparse,gc,json,os,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from common import ROOT,TOPC,read_fbin,sha,write,quality,timing
sys.path[:0]=[str(ROOT),str(ROOT/'baseline')]
from benchmark_similarity_join import OursBackend
from benchmark_index_build import state
from profile_query_pipeline import fingerprint_tensor
from baseline.similarity_join_analysis.stages import query_config

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.cache=a.cache.resolve()
 assert os.environ.get('HITCHER_1M_APPROVED')=='T2I_V1','Formal grid requires approval'
 a.output.parent.mkdir(parents=True,exist_ok=True);assert not a.output.exists()
 r=dict(status='running',method='Ours',dataset='T2I',backend='scan_v6_q32_alias',routing='histogram',context=False,measurements=[])
 write(a.output,r)
 import torch as t
 t.set_grad_enabled(False);t.cuda.init()
 from baseline.query_kernels.layout import extension as layout
 from baseline.query_kernels.routing import extension as routing
 layout();routing()
 x=read_fbin(a.cache/'base.fbin');q=read_fbin(a.cache/'query_10000.fbin');gt=np.load(a.cache/'gt.npy')
 hist=json.loads((ROOT/'V100/index_build_optimization/20260922/T2I.json').read_text())['methods']['cuda_cached_fused']
 args=SimpleNamespace(seed=100,clusters=2000,kmeans_iters=100,index_backend='cuda_cached',quantize_backend='fused',index_options=hist['index_options'])
 # Import/JIT/context initialization precede preparation; full base H2D is measured below.
 b=OursBackend(np.array(x[:1]),args);b.sync();start=time.perf_counter();b.x=t.from_numpy(np.array(x)).cuda();b.build();b.sync()
 r['index_prepare_s']=time.perf_counter()-start;r['build_details']=b.detail;r['versions']=b.version
 r['index_fingerprints']={k:fingerprint_tensor(v) for k,v in state(b).items()}
 prior=json.loads((ROOT/'V100/query_optimization/20261008/T2I.json').read_text())['index_fingerprints']
 assert r['index_fingerprints']==prior,'P0 index changed';r['same_as_p0']=True
 start=time.perf_counter();snapshot={k:v.cpu() for k,v in state(b).items()};t.save(dict(state=snapshot,dim=b.dim),a.cache/'ours_p0.pt');r['serialize_and_copy_s']=time.perf_counter()-start
 del snapshot,b.x;gc.collect();b.sync();r['index_cache_sha256']=sha(a.cache/'ours_p0.pt')
 start=time.perf_counter();qh=t.from_numpy(np.array(q)).pin_memory();r['host_query_prepare_s']=time.perf_counter()-start
 raw=a.cache/'ours_outputs'/a.output.parent.name;raw.mkdir(parents=True,exist_ok=False)
 for batch in [1000,10000]:
  for c in TOPC:
   row=dict(batch_size=batch,top_c=c,trials=[])
   def query():
    gpu_q=qh[:batch].to('cuda',non_blocking=False)
    ids,scores=b.integration.full_pipeline_search_from_raw_queries(gpu_q,b.dim,b.p,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,c,10,2000)
    hi=ids.to(t.int64).cpu().numpy();hs=scores.float().cpu().numpy();b.sync();return hi,hs
   with query_config('scan_v6_q32_alias','histogram'):
    for rep in range(-2,5):
     b.sync();start=time.perf_counter();ids,scores=query();elapsed=time.perf_counter()-start
     check=quality(ids,gt[:batch],len(x));assert check['valid'] and np.isfinite(scores).all()
     out=raw/f'b{batch}_c{c}_r{rep}.npz';np.savez(out,ids=ids,scores=scores)
     row['trials'].append(dict(rep=rep,seconds=elapsed,**check,output=str(out),output_sha256=sha(out)))
   actual=[z for z in row['trials'] if z['rep']>=0];stats=timing([z['seconds'] for z in actual])
   row.update(timing=stats,qps=batch/stats['median_s'],recall_at_10=float(np.mean([z['recall_at_10'] for z in actual])))
   assert max(z['recall_at_10'] for z in row['trials'])==min(z['recall_at_10'] for z in row['trials'])
   r['measurements'].append(row);write(a.output,r);print('OURS',batch,c,round(row['qps']),row['recall_at_10'],flush=True)
 r['status']='complete';write(a.output,r)
if __name__=='__main__':main()
