"""Base-only deterministic shortlist; does not read any historical quality files."""
from .common import *
from .allocator import select_pool,enumerate_candidates

def shortlist(meta):
 allrows,pool,top1,baselines,oracle,targets=select_pool(meta)
 dual=[r for r in pool if len(r['bits'])==3];chosen=[]
 for bits in [[16,8,4],[10,8,7]]:
  rows=[r for r in dual if r['bits']==bits];widths=sorted(set(r['stage1_dim'] for r in rows))
  at=sorted(set(np.round(np.linspace(0,len(widths)-1,min(4,len(widths)))).astype(int))) if widths else []
  for j in at:
   h=widths[j];chosen.append(min([r for r in rows if r['stage1_dim']==h],key=lambda r:(r['theoretical_distortion'],r['resident_bytes'],r['dims'])))
 assert len(chosen)<=8
 return dict(shortlist=chosen,p1_pool=pool,top1=top1,baselines=baselines,oracle=list(oracle.values()),targets=targets)

def sample_ids(mapping,seed):
 rng=np.random.default_rng(seed);ids=rng.choice(len(mapping),2304,replace=False)
 return np.array(mapping)[ids[:256]],np.array(mapping)[ids[256:]]

def upper_bound(diff,alpha=.05/6,reps=50000):
 """Query-paired percentile bootstrap, Bonferroni over 3 candidates x 2 looks."""
 a=np.asarray(diff,dtype=float);rng=np.random.default_rng(100);v=[]
 for st in range(0,reps,250):v.extend(a[rng.integers(0,len(a),(min(250,reps-st),len(a)))].mean(1))
 return float(np.quantile(v,1-alpha))
