"""Shared W3 decision metrics and exact, unsmoothed Pareto selection."""
import csv
import hashlib
import math
from pathlib import Path

import numpy as np


def decision_metrics(flags, truth):
    flags, truth = np.asarray(flags, dtype=bool), np.asarray(truth, dtype=bool)
    if flags.ndim != 1 or flags.shape != truth.shape or not len(flags):
        raise ValueError('Expected equal nonempty query-level flag arrays')
    tp = int((flags & truth).sum())
    fp = int((flags & ~truth).sum())
    fn = int((~flags & truth).sum())
    tn = int((~flags & ~truth).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                duplicate_recall=tp/(tp+fn) if tp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                agreement=(tp+tn)/len(flags), retained_queries=int((~flags).sum()))


def pareto_frontier(rows, recall_key='duplicate_recall', qps_key='qps'):
    """Call separately per method/dataset/Q/tau. Retain equal-coordinate ties.

    No tolerance, interpolation, quality extrapolation or synthetic points.
    Unmeasured/undefined recall points are excluded. Nonfinite points are errors.
    """
    valid = []
    for row in rows:
        if row[recall_key] is None:
            continue
        r, q = float(row[recall_key]), float(row[qps_key])
        if not math.isfinite(r) or not math.isfinite(q) or not 0 <= r <= 1 or q <= 0:
            raise ValueError('Invalid measured recall/QPS')
        valid.append((row, r, q))
    result = []
    for row, r, q in valid:
        if not any(rr >= r and qq >= q and (rr > r or qq > q) for _, rr, qq in valid):
            result.append(row)
    return sorted(result, key=lambda row: (float(row[recall_key]), float(row[qps_key])))


def load_raw_csv(path, approved_root):
    """Only accept raw CSV inside this run; resolve symlinks before checking."""
    path, root = Path(path).resolve(), Path(approved_root).resolve()
    if 'polished' in path.parts or not path.is_relative_to(root) or path.suffix != '.csv':
        raise ValueError('Plot input must be an approved raw measured CSV')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    return rows, dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
