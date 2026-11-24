"""Prepare fixed CPU inputs and independent quality pairs; no GPU work."""
import json
from pathlib import Path
import numpy as np
import torch
from .common import ROOT, RUN, CACHE, DATASET, dump, digest


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    previous = json.loads((ROOT/'V100/index_build_comparison/20261118_formal_v1/DATA.json').read_text())[DATASET]
    base = Path(previous['base_path'])
    assert digest(base) == previous['file_sha256']
    n, d = np.fromfile(base, '<i4', count=2)
    expected_dim = 200 if DATASET == 'T2I' else 128
    assert (n, d) == (1000000, expected_dim)
    # mmap avoids loading the unused N×K loss cache into memory.
    source = ROOT/('kmeans_cache.pt' if DATASET == 'T2I' else 'kmeans_cache_sift.pt')
    state = torch.load(source, map_location='cpu', mmap=True, weights_only=False)
    centers = np.ascontiguousarray(state['centers'].numpy(), dtype='<f4')
    labels = np.ascontiguousarray(state['assignments'].numpy(), dtype='<u4')
    assert centers.shape == (2000, expected_dim) and labels.shape == (n,)
    assert np.isfinite(centers).all() and labels.max() < len(centers)
    centers.tofile(CACHE/'centers.f32'); labels.tofile(CACHE/'labels.u32')
    ids = np.random.default_rng(100).choice(n, 10000, replace=False).astype('<u4')
    ids.tofile(CACHE/'sample_ids.u32')
    queryfile = ROOT/('Text2Image/query.public.100K.fbin' if DATASET == 'T2I' else 'SIFT/sift_query.fbin')
    qn, qd = np.fromfile(queryfile, '<i4', count=2)
    assert qd == d and qn >= len(ids)
    q = np.fromfile(queryfile, '<f4', offset=8, count=len(ids)*d).reshape(-1, d)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    np.save(CACHE/'query_pairs.npy', q, allow_pickle=False)
    files = [base, CACHE/'centers.f32', CACHE/'labels.u32', CACHE/'sample_ids.u32', CACHE/'query_pairs.npy']
    dump(RUN/'DATA.json', dict(dataset=DATASET,n=int(n), d=int(d), k=2000, padded_dim=int((d+63)//64*64), base=str(base),
        partition_source=str(source), partition_is_historical_p0=False,
        quality='fixed random base samples paired with first 10K independent queries; not Recall',
        source_size=source.stat().st_size, source_mtime_ns=source.stat().st_mtime_ns,
        files={str(f):digest(f) for f in files}, cluster_count_min=int(np.bincount(labels,minlength=2000).min()),
        cluster_count_max=int(np.bincount(labels,minlength=2000).max())))


if __name__ == '__main__':
    main()
