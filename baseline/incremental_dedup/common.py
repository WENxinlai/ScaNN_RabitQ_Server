"""Shared input, numerical reference and audit contracts (no ANN imports)."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import threading
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = {
    'LAION': ('LAION/img_emb_0.npy', 'LAION/text_emb_0.npy', 10000, [.30, .35, .40, .45, .50]),
    'T2I': ('Text2Image/base.1M.fbin', 'Text2Image/query.public.100K.fbin', 10000, [.50, .55, .60, .65, .70]),
    'SIFT': ('SIFT/sift_base.fbin', 'SIFT/sift_query.fbin', 2000, [.90, .95, .98]),
}
BAND = 1e-4


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def sha_array(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def source_manifest():
    files = [ROOT / n for n in ['scann_indexing.py', 'gemini_quantize.py', 'integration_copy.py',
                                'baseline/benchmark_similarity_join.py']]
    for folder in ['baseline/incremental_dedup', 'baseline/query_kernels', 'baseline/index_build_kernels']:
        files += [p for p in (ROOT / folder).iterdir() if p.suffix in {'.py', '.cu', '.cpp', '.sh', '.md'}]
    return {str(p.relative_to(ROOT)): sha_file(p) for p in sorted(set(files))}


def read_vectors(path):
    path = Path(path)
    if path.suffix == '.npy':
        x = np.load(path, mmap_mode='r', allow_pickle=False)
        assert x.ndim == 2 and x.dtype.kind == 'f'
        return x
    with path.open('rb') as f:
        n, d = np.fromfile(f, dtype='<i4', count=2).tolist()
    assert path.stat().st_size == 8 + n * d * 4
    return np.memmap(path, mode='r', dtype='<f4', offset=8, shape=(n, d))


def normalize(x):
    x = np.array(x, dtype=np.float32, order='C', copy=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    # Fail explicitly instead of silently changing the promised S cardinality.
    if not np.isfinite(x).all() or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError('Invalid input row: requires a shared, recorded exclusion policy')
    return np.ascontiguousarray(x / norms)


def precision():
    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def exact_top1(base, query, dtype='float32', query_tile=128, base_tile=65536):
    """Exhaustive all-S reference; lowest S row wins exact ties."""
    import torch
    precision()
    dt = getattr(torch, dtype)
    xb = torch.as_tensor(base, device='cuda', dtype=dt)
    scores, ids = [], []
    for begin in range(0, len(query), query_tile):
        q = torch.as_tensor(query[begin:begin + query_tile], device='cuda', dtype=dt)
        best = torch.full((len(q),), -torch.inf, device='cuda', dtype=dt)
        index = torch.full((len(q),), -1, device='cuda', dtype=torch.int64)
        for lo in range(0, len(base), base_tile):
            val, idx = (q @ xb[lo:lo + base_tile].T).max(1)
            better = val > best
            index = torch.where(better, idx + lo, index)
            best = torch.maximum(best, val)
        scores.append(best.cpu().numpy())
        ids.append(index.cpu().numpy())
    return np.concatenate(scores), np.concatenate(ids)


def reference(base, query, thresholds):
    score, witness = exact_top1(base, query)
    near = np.zeros(len(query), dtype=bool)
    for tau in thresholds:
        near |= np.abs(score.astype('f8') - tau) <= BAND
    resolved = score.astype('f8')
    if near.any():
        resolved[near], witness[near] = exact_top1(base, query[near], dtype='float64', query_tile=32)
    return dict(score_fp32=score, score=resolved, witness=witness, fp64_checked=near)


def pair_scores(query):
    """Shared preparation only; never used as a method's timed prediction."""
    import torch
    precision()
    q = torch.as_tensor(query, device='cuda')
    out = np.empty((len(q), len(q)), dtype=np.float32)
    for lo in range(0, len(q), 128):
        out[lo:lo + 128] = (q[lo:lo + 128] @ q.T).cpu().numpy()
    return out


def greedy_dedup(query, ids, tau, similarities=None):
    """Original numeric query-ID order; compare only previously kept rows.

    FP32 normalized dot products, FP64 resolution within BAND of tau.
    Return positions into the original array and rejection witnesses.
    """
    sim = pair_scores(query) if similarities is None else similarities
    kept = []
    rejected = []
    for i in np.argsort(ids, kind='stable'):
        if not kept:
            kept.append(int(i))
            continue
        scores = sim[i, kept].astype('f8')
        near = np.abs(scores - tau) <= BAND
        if near.any():
            js = np.asarray(kept)[near]
            scores[near] = np.einsum('ij,j->i', query[js].astype('f8'), query[i].astype('f8'))
        hit = np.flatnonzero(scores >= tau)
        if len(hit):
            rejected.append((int(ids[i]), int(ids[kept[int(hit[0])]])))
        else:
            kept.append(int(i))
    return np.asarray(kept, dtype='i8'), rejected


def metrics(pred, truth):
    pred, truth = np.asarray(pred, dtype=bool), np.asarray(truth, dtype=bool)
    assert pred.shape == truth.shape and pred.ndim == 1
    tp, fp = int((pred & truth).sum()), int((pred & ~truth).sum())
    fn, tn = int((~pred & truth).sum()), int((~pred & ~truth).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, positive_fraction=float(truth.mean()) if len(truth) else None,
                recall=tp / (tp + fn) if tp + fn else None,
                precision=tp / (tp + fp) if tp + fp else None)


class Monitor:
    """Capture all process ownership, including Ray workers, for later audit."""
    def __init__(self, path):
        self.path = Path(path)
        self.stop = threading.Event()

    def __enter__(self):
        def work():
            with self.path.open('x') as f:
                while not self.stop.is_set():
                    cmd = ['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader']
                    procs = ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader']
                    row = {'unix': time.time(), 'gpus': subprocess.getoutput(' '.join(cmd)),
                           'processes': subprocess.getoutput(' '.join(procs))}
                    f.write(json.dumps(row) + '\n'); f.flush()
                    self.stop.wait(5)
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set(); self.thread.join()
