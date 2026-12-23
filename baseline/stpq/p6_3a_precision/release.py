from .common import *
pids=[read(OUT/d/'AUDIT.json')['pid'] for d in DATASETS]
v=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
others=[int(z.split(',')[0]) for z in v.splitlines() if z.strip()]
remaining=sorted(set(pids)&set(others))
print('remaining workers',remaining)
dump(OUT/'GPU_RELEASE.json',dict(time=time.time(),worker_pids=pids,remaining_workers=remaining))
assert not remaining
