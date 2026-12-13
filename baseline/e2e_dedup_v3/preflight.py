"""Exact FP64 cross-library threshold statistics; not a QPS benchmark."""
import os
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from baseline.stpq.pure_quant_comparison.common import inputs
from baseline.stpq.fixed_cuvs_partition.common import configure, dump, csv_write, array_sha

ROOT = Path('/home/lwx')
OUT = ROOT / 'V100/e2e_dedup_v3/preflight'
TAUS = sorted(set([round(.50 + i*.025, 3) for i in range(20)] + [.99]))

def exclusive():
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    text = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    foreign = [line for line in text.splitlines() if line.split(',')[0].strip() == uuid and int(line.split(',')[1]) != os.getpid()]
    if foreign:
        raise RuntimeError('Foreign GPU process; stopping only this preflight: ' + repr(foreign))

@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/'COHERE_THRESHOLDS.csv').exists(), 'Preserve completed observations'
    configure(); os.sched_setaffinity(0, set(range(16, 24))); exclusive()
    xn, qn, gt = inputs('COHERE')
    hashes = {key: array_sha(a) for key, a in zip(['base', 'query', 'gt'], [xn, qn, gt])}
    x = torch.as_tensor(np.array(xn), device='cuda', dtype=torch.float64)
    x /= x.norm(dim=1, keepdim=True).clamp_min(1e-300)
    q = torch.as_tensor(np.array(qn), device='cuda', dtype=torch.float64)
    q /= q.norm(dim=1, keepdim=True).clamp_min(1e-300)
    counts = np.zeros((len(q), len(TAUS)), dtype=np.int64)
    maxima = np.zeros(len(q), dtype=np.float64)
    witnesses = np.zeros(len(q), dtype=np.int64)
    for start in range(0, len(q), 256):
        exclusive()
        end = min(start+256, len(q)); qq = q[start:end]
        cc = torch.zeros((len(qq), len(TAUS)), device='cuda', dtype=torch.int64)
        mm = torch.full((len(qq),), -torch.inf, device='cuda', dtype=torch.float64)
        ii = torch.full((len(qq),), -1, device='cuda', dtype=torch.int64)
        for bs in range(0, len(x), 65536):
            scores = qq @ x[bs:bs+65536].T
            value, index = scores.max(1); better = value > mm
            ii = torch.where(better, index+bs, ii); mm = torch.maximum(value, mm)
            for j, tau in enumerate(TAUS):
                cc[:,j] += (scores >= tau).sum(1)
        counts[start:end] = cc.cpu().numpy(); maxima[start:end] = mm.cpu().numpy(); witnesses[start:end] = ii.cpu().numpy()
        dump(OUT/'PROGRESS.json', dict(status='exact_fp64_threshold_scan', queries_done=end, queries_total=len(q), pid=os.getpid()))
    assert np.isfinite(maxima).all() and np.all(np.diff(counts, axis=1) <= 0)
    rows = [dict(dataset='COHERE', batch=b, tau=t, duplicate_queries=int((counts[:b,j]>0).sum()),
                 duplicate_rate=float((counts[:b,j]>0).mean()), duplicate_pairs=int(counts[:b,j].sum()))
            for b in [1000,10000] for j,t in enumerate(TAUS)]
    csv_write(OUT/'COHERE_THRESHOLDS.csv', rows)
    csv_write(OUT/'COHERE_GT_MAX_SCORES.csv', [dict(query_id=i, witness=int(witnesses[i]), cosine_fp64=float(maxima[i])) for i in range(len(q))])
    # Locked solely from exact dataset statistics, before any method measurements.
    candidates = [r for r in rows if r['batch']==10000 and r['tau']>=.70 and r['duplicate_queries']>0]
    primary = min(candidates, key=lambda r: (abs(r['duplicate_rate']-.2238), -r['tau']))
    strict = min([r for r in candidates if r['tau']>primary['tau']], key=lambda r: (abs(r['duplicate_rate']-.055), -r['tau']))
    dump(OUT/'THRESHOLD_LOCK.json', dict(primary=primary, strict=strict, taus=[primary['tau'],strict['tau']],
        rule='Among tau>=0.70, closest query duplicate rate to archived LAION Q10K tau0.90 (0.2238); then higher tau closest to archived GIST tau0.95 (0.055). No method results used.',
        reference_rates=dict(LAION_Q1000=.24, LAION_Q10000=.2238, GIST_tau090=.744, GIST_tau095=.055)))
    dump(OUT/'AUDIT.json', dict(status='complete', input_sha256=hashes, pairs_scanned=len(x)*len(q),
        arithmetic='FP64 normalization and blocked full-library dot products; all cross pairs counted, not truncated Top100',
        query_counts=[1000,10000], tau_grid=TAUS, scores_sha256=array_sha(maxima),
        source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(), gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    dump(OUT/'PROGRESS.json', dict(status='complete', pid=os.getpid()))

if __name__ == '__main__':
    main()
