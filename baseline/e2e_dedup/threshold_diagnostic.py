"""Read-only W3 diagnosis from saved exact cosine top-10 IDs.

Recompute their scores in FP64; no ANN inference or performance timing.
This is an embedding-threshold oracle, not human semantic duplicate labels.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'V100/e2e_dedup/preflight'


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    # Avoid the CPU cores reserved for the stage-2 queue.
    cores = sorted(os.sched_getaffinity(0))[-2:]
    os.sched_setaffinity(0, cores)
    OUT.mkdir(parents=True, exist_ok=True)
    summary, provenance = [], []
    for ds in ['LAION', 'SIFT', 'GIST']:
        src = ROOT / '.cache/e2e_final/stage2_local/input' / ds
        x = np.load(src / 'base.npy', mmap_mode='r')
        q = np.load(src / 'query.npy', mmap_mode='r')
        ids = np.load(src / 'gt.npy')
        assert ids.shape == (len(q), 10)
        assert ((ids >= 0) & (ids < len(x))).all()
        scores, winners = [], []
        for start in range(0, len(q), 64):
            ii = ids[start:start + 64]
            xx = np.asarray(x[ii], dtype=np.float64)
            qq = np.asarray(q[start:start + 64], dtype=np.float64)
            numerator = np.einsum('bkd,bd->bk', xx, qq, optimize=False)
            denominator = np.linalg.norm(xx, axis=2) * np.linalg.norm(qq, axis=1)[:, None]
            # Shared GIST convention: zero vectors have zero cosine score.
            sim = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
            best = sim.argmax(axis=1)
            scores.extend(sim[np.arange(len(ii)), best].tolist())
            winners.extend(ii[np.arange(len(ii)), best].tolist())
        scores = np.asarray(scores)
        thresholds = [.95] if ds == 'SIFT' else [.80, .85, .90, .95]
        near = np.flatnonzero(np.min(np.abs(scores[:, None] - np.array(thresholds)), axis=1) <= 1e-5)
        boundary_audit = []
        if len(near):
            qq = np.asarray(q[near], dtype=np.float64)
            qq /= np.maximum(np.linalg.norm(qq, axis=1, keepdims=True), 1e-300)
            best_scores = np.full(len(near), -np.inf)
            best_ids = np.full(len(near), -1, dtype=np.int64)
            for start in range(0, len(x), 4096):
                xx = np.array(x[start:start+4096], dtype=np.float64)
                xx /= np.maximum(np.linalg.norm(xx, axis=1, keepdims=True), 1e-300)
                sim = qq @ xx.T
                ii = sim.argmax(axis=1)
                ss = sim[np.arange(len(near)), ii]
                changed = ss > best_scores
                best_scores[changed] = ss[changed]
                best_ids[changed] = start + ii[changed]
            for j, qi in enumerate(near):
                boundary_audit.append(dict(query_id=int(qi), previous_score=float(scores[qi]),
                    full_library_fp64_score=float(best_scores[j]), witness=int(best_ids[j]),
                    threshold_flags_unchanged=bool(np.array_equal(scores[qi]>=np.array(thresholds),best_scores[j]>=np.array(thresholds)))))
                scores[qi], winners[qi] = best_scores[j], int(best_ids[j])
        (OUT / f'{ds}_BOUNDARY_AUDIT.json').write_text(json.dumps(boundary_audit, indent=2)+'\n')
        write_csv(OUT / f'{ds}_GT_MAX_SCORES.csv', [
            dict(query_id=i, exact_gt_witness=winners[i], cosine_fp64=float(s))
            for i, s in enumerate(scores)])
        for batch in [b for b in [100, 1000, 10000] if b <= len(q)]:
            for tau in thresholds:
                ss = scores[:batch]
                summary.append(dict(dataset=ds,base_count=len(x),dimension=x.shape[1],queries=batch,
                    tau=tau,positives=int((ss >= tau).sum()),positive_fraction=float((ss >= tau).mean()),
                    near_threshold_1e_5=int((np.abs(ss-tau) <= 1e-5).sum()),
                    min_threshold_margin=float(np.abs(ss-tau).min())))
        manifest = json.loads((src/'MANIFEST.json').read_text())
        provenance.append(dict(dataset=ds,source=str(src),base_shape=list(x.shape),query_shape=list(q.shape),
            gt_ids_sha256=hashlib.sha256(np.ascontiguousarray(ids).view(np.uint8)).hexdigest(),
            manifest=manifest))
    write_csv(OUT/'THRESHOLD_POSITIVES.csv', summary)
    (OUT/'THRESHOLD_DIAGNOSTIC.json').write_text(json.dumps(dict(
        cpu_cores=cores,uses_gpu=False,method='FP64 cosine re-evaluation of existing exact top-10 candidates',
        limitation='Relies on saved exact GT candidate completeness away from thresholds; all cases within 1e-5 of a diagnostic threshold rechecked against the full library in FP64.',
        human_semantic_labels=False,inputs=provenance,rows=summary),indent=2)+'\n')
    lines=['# W3 阈值正例诊断','',
           '固定历史库 S；每条独立 query 在 S 中存在 cosine≥tau 的邻居即为正例。复用精确 top-10 ID，以 FP64 重算 cosine；这是真实向量阈值标签，不是人工语义标签。',
           '距阈值≤1e-5 的查询已用 FP64 对全库复核，详情见各数据集 BOUNDARY_AUDIT.json。未运行性能计时。','',
           '| 数据集 | Q | tau | 正例数 | 占比 | 阈值附近查询数 |',
           '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"|{r['dataset']}|{r['queries']}|{r['tau']}|{r['positives']}|{r['positive_fraction']:.2%}|{r['near_threshold_1e_5']}|")
    (OUT/'THRESHOLD_REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
