#!/usr/bin/env python3
"""Cached-cluster semantic deduplication benchmark.

This is the reproducible reference harness for SIFT/T2I.  It deliberately
keeps the existing k-means caches out of git and reports cache-replay time
separately from a full build estimate.  The pairwise rule matches NeMo's
ranked, earlier-row-only rule; it is not greedy survivor tracking.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

def read_fbin(path: Path, limit: int | None = None) -> np.ndarray:
    with path.open("rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
        n = int(n if limit is None else min(n, limit))
        return np.fromfile(f, dtype=np.float32, count=n * int(d)).reshape(n, int(d))

def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def ranked_cluster_scores(x: torch.Tensor, assignments: torch.Tensor, *, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return max cosine and witness ID for each row, using only earlier ranks."""
    n = x.shape[0]; scores = torch.zeros(n, device=x.device); witnesses = torch.zeros(n, dtype=torch.long, device=x.device)
    order = torch.argsort(assignments, stable=True)
    for ids in torch.split(order, batch):
        # Split by cluster boundaries while retaining the cache's deterministic ID order.
        for cid in torch.unique(assignments[ids]).tolist():
            rows = order[assignments[order] == cid]
            pos = torch.where(torch.isin(rows, ids))[0]
            if not len(pos): continue
            start = int(pos.min()); qrows = rows[pos]
            cand = rows[:start + len(qrows)]
            sim = x[qrows] @ x[cand].T
            tri = torch.arange(len(cand), device=x.device)[None, :] >= (start + torch.arange(len(qrows), device=x.device))[:, None]
            sim.masked_fill_(tri, -torch.inf)
            val, ix = sim.max(1)
            scores[qrows] = torch.where(torch.isfinite(val), val, torch.zeros_like(val))
            witnesses[qrows] = cand[ix]
    return scores, witnesses

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['sift','t2i'], required=True)
    p.add_argument('--thresholds', type=float, nargs='+', default=[.90,.95,.98])
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--limit', type=int, default=1_000_000)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.dataset == 'sift':
        data_path, cache_path = ROOT/'SIFT/sift_base.fbin', ROOT/'kmeans_cache_sift.pt'
    else:
        data_path, cache_path = ROOT/'Text2Image/base.1M.fbin', ROOT/'kmeans_cache.pt'
    x = normalize(read_fbin(data_path, a.limit))
    cache = torch.load(cache_path, map_location='cpu', weights_only=False)
    if len(cache['assignments']) < len(x): raise ValueError('cache has fewer assignments than data')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    xt = torch.from_numpy(x).to(dev); assignments = cache['assignments'][:len(x)].to(dev)
    if dev.type == 'cuda': torch.cuda.synchronize()
    t0 = time.perf_counter(); scores, witnesses = ranked_cluster_scores(xt, assignments, batch=a.batch)
    if dev.type == 'cuda': torch.cuda.synchronize()
    pairwise_s = time.perf_counter() - t0
    score_np, witness_np = scores.cpu().numpy(), witnesses.cpu().numpy()
    rows=[]
    for tau in a.thresholds:
        remove = np.flatnonzero(score_np >= tau).astype(np.int64)
        rows.append({'threshold':tau, 'cosine_threshold':tau, 'removed':int(remove.size), 'retained':int(len(x)-remove.size), 'removal_fraction':float(remove.size/len(x))})
    result={'dataset':a.dataset,'n':len(x),'dim':x.shape[1],'cache':str(cache_path),'metric':'cosine','rule':'ranked earlier-row-only within cached cluster','device':torch.cuda.get_device_name(0) if dev.type=='cuda' else 'cpu','pairwise_s':pairwise_s,'thresholds':rows,'witness_checksum':int(witness_np.sum())}
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__': main()
