"""Independent CPU replay of every saved feasible grid row and its minima."""
import csv,gzip,json,importlib.util,hashlib,math
from pathlib import Path
import numpy as np
ROOT=Path('/home/lwx');OUT=ROOT/'V100/stpq/template_ablation'
spec=importlib.util.spec_from_file_location('frozen',ROOT/'baseline/stpq/p2a_validation/allocator.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
z=json.loads((OUT/'RESULTS.json').read_text());meta=json.loads((ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json').read_text());c={int(k):v for k,v in z['constants'].items()}
best={};counts={d:0 for d in meta};scanned=0
with gzip.open(OUT/'FEASIBLE_GRID.csv.gz','rt') as f:
 for row in csv.DictReader(f):
    ds=row['dataset'];m=meta[ds];dims=list(map(int,row['dims'].split(':')));bits=list(map(int,row['bits'].split(':')));tier=int(row['tiers']);mem=int(row['resident_bytes']);dist=float(row['theoretical_distortion']);h=float(row['h_energy']);hm=float(row['hm_energy'])
    assert sum(dims)==len(m['eigenvalues']) and all(d>0 and d%32==0 for d in dims)
    assert all(16>=b>=2 for b in bits) and all(x>y for x,y in zip(bits,bits[1:]))
    assert mem==a.resident(m,dims,bits)<=m['cap_bytes']
    prefix=np.r_[0,np.cumsum(m['eigenvalues'])];energy=np.diff(prefix[np.r_[0,np.cumsum(dims)]])
    oracle=sum(0 if b==16 else c[b]*e*4.**-b for b,e in zip(bits,energy))
    assert oracle==dist
    assert h==prefix[dims[0]]/prefix[-1] and hm==prefix[sum(dims[:2])]/prefix[-1]
    key=(dist,mem,dims,bits)
    for eta in [.65,.70,.75]:
        names=[]
        if tier==2:
            names.append('unconstrained_2tier_no_eta')
            if h+1e-15>=eta:names.append('unconstrained_2tier')
        else:
            names.append('unconstrained_3tier_no_eta')
            if h+1e-15>=eta:names.append('unconstrained_3tier_stage1_h')
            if hm+1e-15>=eta:names.append('unconstrained_3tier_stage1_hm')
        for n in names:
            k=(ds,eta,n)
            if k not in best or key<best[k]:best[k]=key
    counts[ds]+=1;scanned+=1
for r in z['theory']:
 k=(r['dataset'],r['eta'],r['scheme'])
 if k in best:assert best[k]==(r['theoretical_distortion'],r['resident_bytes'],r['dims'],r['bits'])
assert counts==z['feasible_enumeration_counts']
assert all(Path(v['path']).resolve() in [Path(x).resolve() for x in z['allowed_read_paths']] or Path(v['path']).is_relative_to(OUT) for v in z['opened_files'] if not v['writing'])
assert len(z['blocked_guard_tests'])==3
# Verify each selected quantization representation and footprint metadata are finite.
for r in z['measured']:
 assert math.isclose(r['residual_sse']/r['residual_energy'],r['normalized_mse'],rel_tol=1e-15)
 assert all(s.get('packing_roundtrip',s['bits']==16) for s in r['segments'])
(OUT/'GRID_AUDIT.json').write_text(json.dumps(dict(status='pass',feasible_rows_checked=scanned,counts=counts,unconstrained_minima_replayed=True,storage_and_distortion_recomputed=True,allowlist_reads_checked=True,raw_sse_ratios_checked=True),indent=2)+'\n')
print('Independent grid audit passed:',scanned,'rows')
