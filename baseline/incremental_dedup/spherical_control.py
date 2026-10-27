"""Paired clustering-only LAION diagnostic; no end-to-end NeMo benchmark."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np

from baseline.incremental_dedup.common import ROOT, Monitor, precision, sha_array, sha_file, write_json
from baseline.incremental_dedup.cluster_coverage import exact_coverage, rules, table

K, TAU, SEED, MAX_ITER, TOL = 1000, .35, 100, 300, 1e-4


def model(init, iterations, clusters=K):
    # Keep the installed NeMo stage's actual cuML construction and defaults.
    from nemo_curator.stages.deduplication.semantic.kmeans import KMeansReadFitWriteStage
    from pylibraft.common import Handle
    stage = KMeansReadFitWriteStage('id', 'embeddings', '/tmp/unused_spherical_control',
        'parquet', n_clusters=clusters, max_iter=iterations, random_state=SEED,
        init=init, n_init=1, tol=TOL)
    stage._raft_handle = Handle()
    stage.setup()
    return stage.kmeans


def unit_centers(centers, previous=None):
    import cupy as cp
    norms = cp.linalg.norm(centers, axis=1)
    zero = norms == 0
    if previous is None:
        assert not bool(zero.any()), 'Zero initial center'
    result = centers / cp.where(zero, 1, norms)[:, None]
    if previous is not None:
        result[zero] = previous[zero]
    return result, int(zero.sum())


def validate(out):
    import cupy as cp
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(256, 8)).astype('f4')
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    c = x[[0, 30, 60, 90]].copy()
    gx, gc = cp.asarray(x), cp.asarray(c)
    unchanged = cp.asnumpy(model(gc, 0, 4).fit(gx).cluster_centers_)
    assert np.array_equal(unchanged, c)
    labels = ((x[:, None, :].astype('f8') - c.astype('f8')) ** 2).sum(2).argmin(1)
    expected = np.stack([x[labels == i].astype('f8').mean(0) for i in range(4)])
    means = model(gc, 1, 4).fit(gx).cluster_centers_
    error = float(np.abs(cp.asnumpy(means) - expected).max())
    assert error < 1e-6
    sphere, zero = unit_centers(means, gc)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    spherical_error = float(np.abs(cp.asnumpy(sphere) - expected).max())
    assert spherical_error < 1e-6 and zero == 0
    sl = cp.asnumpy(model(sphere, 0, 4).fit(gx).labels_)
    assert np.array_equal(sl, (x.astype('f8') @ expected.T).argmax(1))
    rules(out/'COVERAGE_RULES.json')
    write_json(out/'STEP_VALIDATION.json', dict(status='passed',
        explicit_init_zero_step_unchanged=True, lloyd_step_cpu_max_error=error,
        spherical_step_cpu_max_error=spherical_error, spherical_labels_equal_cpu_cosine=True,
        note='Installed cuML n_iter_ is offset; outer loop counts actual one-step fits.'))


def fit_pair(x, initial, spherical, out, cache, state):
    import cupy as cp
    name = 'spherical' if spherical else 'l2_control'
    centers = initial.copy()
    rows = []
    started = time.perf_counter()
    for iteration in range(1, MAX_ITER + 1):
        fitted = model(centers, 1).fit(x)
        updated = fitted.cluster_centers_.copy()
        zeros = 0
        if spherical:
            updated, zeros = unit_centers(updated, centers)
        shift = float(cp.sum((updated.astype('f8') - centers.astype('f8')) ** 2))
        norms = cp.linalg.norm(updated, axis=1)
        rows.append(dict(iteration=iteration, shift_squared=shift,
            min_center_norm=float(norms.min()), max_center_norm=float(norms.max()),
            zero_norm_centers=zeros, elapsed_s=time.perf_counter()-started))
        centers = updated
        if iteration == 1 or iteration % 10 == 0 or shift <= TOL:
            table(out/f'{name}_ITERATIONS.csv', rows)
            state.update(phase=name, iteration=iteration, shift_squared=shift)
            write_json(out/'PROGRESS.json', state)
            print(name, iteration, 'shift', shift, flush=True)
        if shift <= TOL:
            break
    table(out/f'{name}_ITERATIONS.csv', rows)
    # Explicit zero-step fit predicts using final centers, including the last
    # spherical normalization; fit(max_iter=1).labels_ precedes that normalization.
    final = model(centers, 0).fit(x)
    np.save(cache/f'{name}_centers.npy', cp.asnumpy(centers))
    labels = cp.asnumpy(final.labels_).astype('i4')
    assert np.isfinite(cp.asnumpy(centers)).all()
    if spherical:
        assert float(cp.max(cp.abs(cp.linalg.norm(centers, axis=1)-1))) < 1e-6
    return labels, centers, dict(method=name, updates=iteration,
        stop_reason='center_shift_tolerance' if shift <= TOL else 'max_iter',
        final_shift_squared=shift, diagnostic_fit_wall_s=time.perf_counter()-started,
        initial_sha256=sha_array(cp.asnumpy(initial)),
        final_centers_sha256=sha_file(cache/f'{name}_centers.npy'))


def audit_assignments(x, labels, centers, spherical):
    import cupy as cp
    # All Q plus a spread of 128 S rows, independent FP64 distance/cosine check.
    ids = np.r_[np.linspace(0, 999999, 128, dtype=int), np.arange(1000000, 1010000)]
    c = cp.asnumpy(centers).astype('f8')
    worst = 0.
    ties = 0
    for start in range(0, len(ids), 256):
        part = ids[start:start+256]
        a = cp.asnumpy(x[part]).astype('f8')
        score = a @ c.T
        if spherical:
            score /= np.linalg.norm(c, axis=1)[None, :]
        else:
            score = 2*score - (c*c).sum(1)[None, :]
        regret = score.max(1) - score[np.arange(len(part)), labels[part]]
        worst = max(worst, float(regret.max()))
        ties += int((score.argmax(1) != labels[part]).sum())
        assert np.all(regret < 2e-6)
    return dict(checked=len(ids), max_fp64_assignment_regret=worst,
        non_argmax_within_numerical_tolerance=ties, tolerance=2e-6)


def evaluate(name, labels, base, query, ids, gt, out, cache):
    sl, ql = labels[:len(base)], labels[len(base):]
    assert labels.shape == (len(base)+len(query),)
    assert labels.min() >= 0 and labels.max() < K
    np.savez_compressed(cache/f'{name}_labels.npz', base=sl, query=ql, query_ids=ids)
    exact = exact_coverage(base, query, sl, ql, TAU)
    covered = exact['scores'] >= TAU
    truth = gt['truth']
    assert not (covered & ~truth).any()
    assert np.all(exact['scores'] <= gt['score'] + 1e-5)
    witness = exact['witness']
    valid = np.flatnonzero(witness >= 0)
    assert np.array_equal(sl[witness[valid]], ql[valid])
    errors = []
    for start in range(0, len(valid), 256):
        ii = valid[start:start+256]
        scores = np.sum(query[ii].astype('f8') * base[witness[ii]].astype('f8'), axis=1)
        assert np.array_equal(scores >= TAU, covered[ii])
        errors.extend(np.abs(scores-exact['scores'][ii]).tolist())
    # Independent CPU FP64 exhaustive same-cluster S checks, including misses.
    spot_max = 0.
    for qi in np.linspace(0, len(query)-1, 32, dtype=int):
        si = np.flatnonzero(sl == ql[qi])
        if len(si):
            value = float((base[si].astype('f8') @ query[qi].astype('f8')).max())
            assert (value >= TAU) == bool(covered[qi])
            spot_max = max(spot_max, abs(value-exact['scores'][qi]))
    assert spot_max < 1e-5 and max(errors, default=0.) < 1e-5
    rows = [dict(query_row_id=int(ids[i]), cluster=int(ql[i]),
        reference_positive=int(truth[i]), full_S_score=float(gt['score'][i]),
        historical_candidates=int(exact['counts'][i]), cluster_S_score=float(exact['scores'][i]),
        cluster_S_witness=int(witness[i]), covered=int(covered[i]),
        fp64_checked=int(exact['fp64_checked'][i])) for i in range(len(query))]
    table(out/f'{name}_QUERIES.csv', rows)
    sc, qc = np.bincount(sl, minlength=K), np.bincount(ql, minlength=K)
    table(out/f'{name}_CLUSTERS.csv', [dict(cluster=i, history_rows=int(sc[i]),
        query_rows=int(qc[i])) for i in range(K)])
    return dict(method=name, queries=len(query), positives=int(truth.sum()),
        covered=int(covered.sum()), coverage=float(covered.sum()/truth.sum()),
        queries_with_history=int((exact['counts']>0).sum()),
        positives_with_history=int(((exact['counts']>0)&truth).sum()),
        mixed_clusters=int(((sc>0)&(qc>0)).sum()),
        mean_history_candidates=float(exact['counts'].mean()),
        false_positives=int((covered&~truth).sum()),
        labels_path=str(cache/f'{name}_labels.npz'),
        labels_sha256=sha_file(cache/f'{name}_labels.npz'),
        witness_audit_count=len(valid), max_witness_fp64_error=max(errors, default=0.),
        exhaustive_spot_count=32, max_exhaustive_spot_error=spot_max), covered


def report(out, state):
    try:
        import matplotlib
    except ModuleNotFoundError:
        # The NeMo venv intentionally has no plotting dependency. Reuse TCR for
        # CPU-only rendering without changing the measured environment.
        subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'), '-B', '-c',
            'import json,sys; from pathlib import Path; '
            'from baseline.incremental_dedup.spherical_control import report; '
            'report(Path(sys.argv[1]), json.load(sys.stdin))', str(out)],
            input=json.dumps(state), text=True, check=True, cwd=ROOT)
        return
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results = state['results']
    paired = {r['method']:r for r in results}
    l2, spherical = paired['l2_control'], paired['spherical']
    cols = ['method','queries_with_history','positives_with_history','covered','positives','coverage','mixed_clusters']
    table(out/'SUMMARY.csv', [{c:r[c] for c in cols} for r in results])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    names = ['Historical\nofficial L2','Native L2\nshared init','Paired L2','Spherical']
    for ax, key, den, title in zip(axes, ['queries_with_history','covered'], [10000,5549],
            ['Queries in clusters containing S','Positive queries with a qualifying S match']):
        values = [r[key]/den*100 for r in results]
        ax.bar(names, values, color=['#999999','#a7b9cb','#4277a5','#de8b38'])
        upper = max(.01, max(values)*1.6)
        for i, val in enumerate(values):
            ax.text(i, val+upper*.02, f'{val:.3f}%\n({results[i][key]}/{den})', ha='center', fontsize=9)
        ax.set_ylim(0, upper); ax.set_ylabel('Percent (zoomed scale)'); ax.set_title(title, fontsize=10)
    fig.suptitle('LAION: S=1M, Q=10K, K=1000, cosine threshold=0.35\nZoomed percentage axes; exact counts shown')
    fig.savefig(out/'CLUSTERING_CONTROL.png', dpi=180); plt.close(fig)
    lines = ['# LAION 聚类方式对照', '',
        f"结论：成对 L2 覆盖率 {l2['coverage']:.4%}，球面 K-means 覆盖率 {spherical['coverage']:.4%}。球面版本覆盖 {spherical['covered']}/{spherical['positives']} 条应删 query，仍有 {spherical['queries']-spherical['queries_with_history']}/{spherical['queries']} 条 query 落入完全没有历史图片的簇。", '',
        '固定同一份 S=1,000,000、Q=10,000、K=1000、τ=0.35，对 S∪Q 联合聚类。Q 内重复保留。', '',
        '| 方法 | 落入含历史 S 簇的 Q | 应删 Q 中单簇可找到达标 S | 覆盖率 |',
        '|---|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['method']} | {r['queries_with_history']}/10000 | {r['covered']}/5549 | {r['coverage']:.4%} |")
    lines += ['', '主对照为 paired L2（l2_control）与 spherical：共享初始化、cuML 单步更新、停止规则及所有数据；唯一区别为每轮更新后的中心归一化。',
        'native_l2_shared_init 使用相同中心的一次原生 300 轮上限 fit，用于检查逐轮适配影响。historical_official_l2 复用此前原始官方流程标签，初始化与执行路径不同，只作背景参照。', '',
        '覆盖率通过每条 Q 穷举所在簇的全部 S 计算，分母为完整 S 参考中的 5549 条正例。使用原始归一化 FP32，关闭 TF32，阈值附近 FP64。',
        '该实验只诊断分簇造成的漏检；未运行完整官方排序/簇内比较/删除流程，未测端到端 QPS，未更改生产 NeMo 或 Ours。', '',
        '## 控制与验证', '',
        '- cuML 原生 k-means||、seed=100 生成初始中心，然后共同归一化，两个对照从同一字节数组出发。共同初始化不同于旧官方轮次。',
        '- 两个对照均最多 300 次更新；共同停止条件为中心位移平方和≤1e-4。原生 L2 锚点使用库自带停止逻辑。',
        '- 合成数据验证 cuML max_iter=0 保留显式中心、max_iter=1 等于一次 Lloyd 更新；球面更新/余弦分配与 CPU 独立实现一致。',
        '- 每个新分区：全 10000 条 Q 加 128 条 S 的最终中心分配由 CPU FP64 复核；全部有效 S witness 的阈值判定复核，32 条 Q 穷举簇内 S 抽查。',
        '- 数据、ID、参考标签哈希保持一致；百万标签和中心仅存忽略缓存，逐 Q 证据保存于 CSV。', '',
        '每轮收敛轨迹见 *_ITERATIONS.csv；环境、源码及初始化哈希见 ENVIRONMENT.json / INITIALIZATION.json，检查结果见 RESULTS.json。', '',
        '## 结果解释与边界', '',
        f"球面版本比成对 L2 多覆盖 {state['delta']['gained']} 条正例，少覆盖 {state['delta']['lost']} 条；净变化 {state['delta']['net']} 条。",
        '单次固定种子、单个 K、一个数据集，结论限定在本次工作点。改变距离无法自动加入跨簇查找，也不改变官方流程的 Q–Q 比较规则。', '']
    (out/'REPORT.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    out = Path(args.run); out.mkdir(parents=True, exist_ok=True)
    cache = ROOT/'.cache/semantic_dedup_incremental'/out.name
    cache.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', pid=os.getpid(), phase='validation', results=[])
    write_json(out/'PROGRESS.json', state)
    start = time.perf_counter()
    try:
        import cupy as cp
        import torch
        precision()
        with Monitor(out/'GPU.jsonl'):
            validate(out)
            manifest = ROOT/'V100/semantic_dedup_incremental/20261024_cross_set_ours_v1/LAION/data/DATA.json'
            data = json.loads(manifest.read_text()); src = Path(data['cache'])
            base = np.load(data['base_path'], mmap_mode='r')
            query = np.load(src/'query.npy'); ids = np.load(src/'query_ids.npy')
            gt = np.load(src/'reference.npz')
            assert base.shape == (1000000,512) and query.shape == (10000,512)
            for array, key in [(base,'base_sha256'),(query,'query_sha256'),(ids,'query_id_sha256')]:
                assert sha_array(array) == data[key]
            assert np.array_equal(gt['truth'], gt['score'] >= TAU) and gt['truth'].sum() == 5549
            assert np.all(ids[1:] > ids[:-1])
            sources = [Path(__file__), ROOT/'baseline/incremental_dedup/cluster_coverage.py',
                ROOT/'baseline/incremental_dedup/common.py', ROOT/'baseline/incremental_dedup/run.sh',
                ROOT/'baseline/nemo_adapter/run.sh', ROOT/'baseline/incremental_dedup/SPHERICAL_CONTROL_PROTOCOL.md']
            pkg = ROOT/'.venvs/nemo_curator/lib/python3.11/site-packages'
            sources += [pkg/'nemo_curator/stages/deduplication/semantic/kmeans.py', pkg/'cuml/cluster/kmeans.pyx']
            write_json(out/'ENVIRONMENT.json', dict(packages={p:importlib.metadata.version(p)
                for p in ['nemo-curator','cuml-cu12','cupy-cuda12x','torch','numpy']},
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version','--format=csv,noheader'],text=True),
                source_sha256={str(p):sha_file(p) for p in sources},
                git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                data_manifest=str(manifest), data_sha256=sha_file(manifest),
                reference_sha256=sha_file(src/'reference.npz'), tf32=False))
            tx = torch.from_numpy(np.concatenate([base,query])).cuda()
            tx = tx / torch.norm(tx, dim=1, keepdim=True)
            torch.cuda.synchronize(); x = cp.asarray(tx)
            print('Generating shared initialization', flush=True)
            raw = model('k-means||', 0).fit(x).cluster_centers_.copy()
            initial, _ = unit_centers(raw)
            cp.cuda.runtime.deviceSynchronize()
            np.save(cache/'initial_raw.npy', cp.asnumpy(raw))
            np.save(cache/'initial_shared_unit.npy', cp.asnumpy(initial))
            write_json(out/'INITIALIZATION.json', dict(seed=SEED, n_clusters=K, n_init=1,
                max_updates=MAX_ITER, tol=TOL, common_stop='sum squared center displacement <= tol',
                initialization='cuML k-means|| max_iter=0, followed by common unit normalization',
                shared_initial_sha256=sha_array(cp.asnumpy(initial)),
                raw_center_file_sha256=sha_file(cache/'initial_raw.npy'),
                shared_center_file_sha256=sha_file(cache/'initial_shared_unit.npy'),cache=str(cache)))
            historical = ROOT/'.cache/semantic_dedup_incremental/20261024_cluster_coverage_v1/LAION/k1000/labels.npz'
            old = np.load(historical)
            assert np.array_equal(old['query_ids'], ids)
            result, _ = evaluate('historical_official_l2', np.r_[old['base'],old['query']],base,query,ids,gt,out,cache)
            result['source_labels_sha256'] = sha_file(historical)
            state['results'].append(result)
            print('Native L2 anchor with shared initialization', flush=True)
            anchor_start = time.perf_counter()
            anchor = model(initial.copy(), MAX_ITER).fit(x)
            labels = cp.asnumpy(anchor.labels_).astype('i4')
            fit_time = time.perf_counter()-anchor_start
            audit = audit_assignments(x, labels, anchor.cluster_centers_, False)
            np.save(cache/'native_l2_shared_init_centers.npy',cp.asnumpy(anchor.cluster_centers_))
            result, _ = evaluate('native_l2_shared_init',labels,base,query,ids,gt,out,cache)
            result.update(assignment_audit=audit,diagnostic_fit_wall_s=fit_time,
                native_reported_n_iter=int(anchor.n_iter_))
            state['results'].append(result); del anchor
            covered = {}
            for spherical in [False,True]:
                labels, centers, fit = fit_pair(x, initial, spherical, out, cache, state)
                audit = audit_assignments(x, labels, centers, spherical)
                result, decisions = evaluate(fit['method'],labels,base,query,ids,gt,out,cache)
                result.update(fit,assignment_audit=audit)
                covered[fit['method']] = decisions
                state['results'].append(result)
                write_json(out/'RESULTS.json', state)
                print('RESULT', result, flush=True)
            a,b = covered['l2_control'],covered['spherical']
            state['delta'] = dict(gained=int((b&~a).sum()),lost=int((a&~b).sum()),net=int(b.sum())-int(a.sum()))
            state.update(status='complete',phase='audited',wall_s=time.perf_counter()-start)
            report(out,state)
            write_json(out/'RESULTS.json',state); write_json(out/'PROGRESS.json',state)
    except Exception:
        state.update(status='failed',error=traceback.format_exc())
        write_json(out/'PROGRESS.json',state)
        raise


if __name__ == '__main__':
    main()
