"""Untimed query workspace audit; no new performance grid or QPS claims."""
from .engine import *

@torch.no_grad()
def main():
 configure();spec=lock();exclusive();ctx=Context(spec['dataset']);ctx.test();rows=[]
 for c in spec['configs']:
  rep=ctx.materialize(c);idx=ctx.index(c,rep,0,'packed');del rep;clear()
  resident=sum(inventory(idx).values())
  for p in [p for p in spec['grid'] if p['config_id']==c['config_id']]:
   for _ in range(2):search(idx,ctx.q,p['top_c'],p['R'],p['local_k'],0)
   torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
   search(idx,ctx.q,p['top_c'],p['R'],p['local_k'],0);torch.cuda.synchronize()
   extra_peak=torch.cuda.max_memory_allocated()-before;absolute_peak=torch.cuda.max_memory_allocated()
   qu,hh=cuda_quality(ctx,c,None,idx,0,ctx.q,ctx.gt,p['top_c'],p['R'],p['local_k'])
   hp=OUT/'point_diagnostics_hits';hp.mkdir(exist_ok=True)
   np.savez_compressed(hp/(c['config_id']+f'_tc{p["top_c"]}_r{p["R"]}.npz'),**hh)
   rows.append(dict(**p,**qu,resident_bytes=resident,query_extra_torch_peak_bytes=extra_peak,
    process_active_peak_bytes=absolute_peak,gpu_uuid=exclusive(),scope='Untimed workspace and quality diagnostic; base retained only for construction, never read by search'))
  del idx;clear();write_csv(OUT/'POINT_DIAGNOSTICS.csv',rows)
 dump(OUT/'POINT_DIAGNOSTICS.json',dict(rows=rows,finished=time.time(),gpu_uuid=exclusive()))

if __name__=='__main__':main()
