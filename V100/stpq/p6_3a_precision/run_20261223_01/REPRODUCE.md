# P6-3A v3 replication

Use /home/lwx on main with the archived P6 inputs, the TCR environment and five idle V100-SXM2-32GB cards. The original run used freeze instead of replay at the P6 base commit. For a new replication, use an unused run ID. Check GPU occupancy and disk beforehand. Run audit before staging changes. Stop on an error. The archived report writer checks for the original selection before rendering interpretation. If the winner changes, inspect all observations and write a new interpretation.

```bash
set -e
cd /home/lwx
nvidia-smi
df -h .
export P63_RUN="replication_$(date +%Y%m%d_%H%M%S)"
export PYTHONDONTWRITEBYTECODE=1
py=/home/lwx/.conda/envs/TCR/bin/python
for stage in replay vectors launch release analyze report plot audit
do
  "$py" -B -m "baseline.stpq.p6_3a_precision.$stage"
done
```

For CPU-only verification of the published data, launch the following from the project root with P63_RUN unset. This reads archived files without creating new measurements.

```bash
/home/lwx/.conda/envs/TCR/bin/python -B - <<'PY'
from baseline.stpq.p6_3a_precision.analyze import *
audit=read(OUT/'AUDIT.json')
assert all(sha(OUT/k)==h for k,h in audit['files'].items())
for ds in DATASETS:
    root=OUT/ds
    point=read(root/'B0_AUDIT.json')['points']
    m=np.load(root/'metrics.npz')['data']
    assert list(m[0,:,:,0].sum(1))==[p['hits'] for p in point]
    assert (m[:,:,:,0]<=m[:,:,:,1]).all()
    e=np.load(root/'error.npz')['data']
    assert np.allclose(np.sqrt((e**2).mean(1)),[r['rmse'] for r in read(root/'SPECS.json')],rtol=0,atol=1e-12)
print(audit['method_counts'],audit['recommended'])
PY
```
