"""Candidate construction depends exclusively on base spectra, storage and shapes."""
import itertools
from .common import *
from baseline.stpq.p2a_validation.allocator import resident
TEMPLATES=[[16,8,4],[10,8,7],[9,7]]
def constants():
 z=read(ROOT/'V100/stpq/p0_execution_aware_validation/constrained_allocator/CALIBRATION.json')
 return {int(k):float(v) for k,v in z['constants'].items()}
def enumerate_candidates(meta):
 c=constants();ev=np.array(meta['eigenvalues']);d=len(ev);pref=np.r_[0,ev.cumsum()];total=pref[-1];rows=[]
 for bits in TEMPLATES:
  for cuts in itertools.combinations(range(32,d,32),len(bits)-1):
   dims=np.diff([0,*cuts,d]).tolist();config=cfg(bits,dims);h=config['stage1_dim'];payload=sum(w*b for w,b in zip(dims,bits));mem=resident(meta,dims,bits)
   if h>256 or payload>8*d or mem>meta['cap_bytes']:continue
   energies=np.diff(pref[[0,*cuts,d]]);dist=sum(0 if b==16 else c[b]*e*4.**-b for b,e in zip(bits,energies))
   rows.append(dict(**config,resident_bytes=mem,average_bits=payload/d,E1=float(pref[h]/total),theoretical_distortion=float(dist),ratio_vs_uniform8=float(dist/(c[8]*total*4.**-8)),template=str(bits)))
 return rows

def select_pool(meta):
 allrows=enumerate_candidates(meta);pool={};top1=set();targets={}
 for bits in TEMPLATES:
  group=[r for r in allrows if r['bits']==bits];widths=sorted(set(r['stage1_dim'] for r in group));wanted=set()
  for eta in [.65,.70,.76,.77,.80]:
   eligible=[h for h in widths if next(r for r in group if r['stage1_dim']==h)['E1']>=eta-1e-15]
   if eligible:
    w=min(eligible);wanted.update(h for h in [w-32,w,w+32] if h in widths)
  targets[str(bits)]=sorted(wanted)
  for h in sorted(wanted):
   candidates=sorted([r for r in group if r['stage1_dim']==h],key=lambda r:(r['theoretical_distortion'],r['resident_bytes'],r['dims']))[:3]
   for r in candidates:pool[r['shape_id']]=r
   if candidates:top1.add(candidates[0]['shape_id'])
 baselines={}
 for name,eta in [('A0',0),('A1',.70),('A2_076',.76),('A2_077',.77)]:
  eligible=[r for r in allrows if r['E1']>=eta-1e-15]
  baselines[name]=min(eligible,key=lambda r:(r['theoretical_distortion'],r['resident_bytes'],r['dims'])) if eligible else None
 oracle=dict(pool)
 for r in baselines.values():
  if r:oracle[r['shape_id']]=r
 return allrows,list(pool.values()),sorted(top1),baselines,oracle,targets
