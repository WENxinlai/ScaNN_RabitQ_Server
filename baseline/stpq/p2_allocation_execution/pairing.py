"""Independent same-card interleaving of baseline and grid-selected fastest target point."""
from .engine import *
from .statistics import ratio_ci,hit_ci

@torch.no_grad()
def run(ds):
 configure();lock();exclusive();root=OUT/'p2_2'/ds;dest=root/'final_pair';dest.mkdir(exist_ok=True)
 ctx=Context(ds);ctx.test();rows=read(root/'RESULTS.json');tc,r,lk=BUDGET[ds];base_name='B3' if ds=='LAION' else 'A1'
 base=next(z for z in rows if z['config_id']==base_name and z['top_c']==tc and z['R']==r)
 cap=read(root/'COMPLETE.json')['cap_bytes'];eligible=[z for z in rows if z['recall']>=FP16[ds]-.002 and z['neighbor_ratio']<=1 and z['resident_bytes']<=cap and z['average_bits']<=8]
 best=max(eligible,key=lambda z:z['qps']);points={'baseline':base,'candidate':best};indices={};funcs={}
 for name,z in points.items():
  c=cfg(z['bits'],z['dims']);rep,idx,mode,_=build(ctx,c);indices[name]=idx
  funcs[name]=lambda q,idx=idx,mode=mode,z=z:search(idx,q,z['top_c'],z['R'],lk,mode)[0]
  del rep;clear()
 measured=interleave(funcs,ctx.q,ctx.gt,dest);raw=read(dest/'RAW.json');a=[z['seconds'] for z in raw if z['name']=='baseline'];b=[z['seconds'] for z in raw if z['name']=='candidate'];ci=ratio_ci(a,b)
 hits={name:hit_counts(fn(ctx.q).cpu().numpy(),ctx.gt) for name,fn in funcs.items()};np.savez_compressed(dest/'PER_QUERY_HITS.npz',**hits)
 same=all(base[k]==best[k] for k in ['shape_id','top_c','R']);out=dict(dataset=ds,baseline=base,best=best,measurements=measured,**ci,quality_delta_ci=hit_ci(hits['candidate'],hits['baseline']),identical_configuration_control=same,performance_pass=ci['ratio']>=1.05 and ci['ci95'][0]>1,gpu_uuid=exclusive(),status='PASS',selection_scope='Post-grid performance confirmation; never fed into A4 selection')
 dump(dest/'RESULT.json',out)
