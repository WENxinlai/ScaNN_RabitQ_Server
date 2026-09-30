#!/usr/bin/env python3
"""Validated FP32 input and cosine GT helpers for nemo_adapter/benchmark.py.

The retired draft runner in this file omitted exact verification and output
filtering. Historical results are preserved but superseded; see PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_fvec(path: Path, limit: int) -> np.ndarray:
    with path.open("rb") as f:
        d = int(np.fromfile(f, dtype="<i4", count=1)[0])
    n = path.stat().st_size // (4 * (d + 1))
    rows = np.memmap(path, mode="r", dtype="<i4", shape=(n, d + 1))
    if not np.all(rows[: min(n, 1024), 0] == d):
        raise ValueError(f"invalid fvecs header in {path}")
    return np.ascontiguousarray(rows[:limit, 1:].view("<f4"))


def read_fbin(path: Path, limit: int) -> np.ndarray:
    with path.open("rb") as f:
        n, d = np.fromfile(f, dtype="<i4", count=2)
        n, d = int(n), int(d)
        return np.fromfile(f, dtype="<f4", count=min(n, limit) * d).reshape(min(n, limit), d)


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("zero/non-finite embedding row")
    return np.ascontiguousarray(x / norm, dtype=np.float32)


def load_data(name: str, base_limit: int = 1_000_000, query_limit: int = 10_000) -> tuple[np.ndarray, np.ndarray]:
    if name == "SIFT":
        base = read_fvec(ROOT / "SIFT/sift_base.fvecs", base_limit)
        query = read_fvec(ROOT / "SIFT/sift_query.fvecs", query_limit)
    elif name == "T2I":
        base = read_fbin(ROOT / "Text2Image/base.1M.fbin", base_limit)
        query = read_fbin(ROOT / "Text2Image/query.public.100K.fbin", query_limit)
    elif name == "LAION":
        base = np.asarray(np.load(ROOT / "LAION/img_emb_0.npy", mmap_mode="r")[:base_limit], dtype=np.float32).copy()
        query = np.asarray(np.load(ROOT / "LAION/text_emb_0.npy", mmap_mode="r")[:query_limit], dtype=np.float32).copy()
    else:
        raise ValueError(name)
    return normalize(base), normalize(query)


def sha(x: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def exact_cosine_top1_gpu(base: np.ndarray, query: np.ndarray, cache_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP32 cosine top-1 using GPU tiles; cache is keyed by array hashes."""
    import torch
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    bh, qh = sha(base), sha(query)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as f:
            if str(f["base_sha256"]) == bh and str(f["query_sha256"]) == qh:
                return f["ids"].copy(), f["scores"].copy()
    torch.backends.cuda.matmul.allow_tf32 = False
    xb = torch.from_numpy(base).cuda()
    ids, scores = [], []
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        for begin in range(0, len(query), 128):
            q = torch.from_numpy(query[begin:begin + 128]).cuda()
            val, idx = (q @ xb.T).max(dim=1)
            scores.append(val.cpu().numpy()); ids.append(idx.cpu().numpy())
    torch.cuda.synchronize()
    ids_np, scores_np = np.concatenate(ids).astype(np.int64), np.concatenate(scores).astype(np.float32)
    np.savez(cache_path, ids=ids_np, scores=scores_np, base_sha256=bh, query_sha256=qh, exact_s=time.perf_counter()-t0)
    del xb
    torch.cuda.empty_cache()
    return ids_np, scores_np



if __name__ == "__main__":
    raise SystemExit("Use baseline/nemo_adapter/benchmark.py; see baseline/nemo_adapter/PROTOCOL.md")
