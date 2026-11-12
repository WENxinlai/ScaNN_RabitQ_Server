"""Locked LAION image-only, two-threshold evaluation orchestration.

Reuses existing algorithm adapters without altering their search/comparison code.
"""
import argparse
import csv
import fcntl
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np

from baseline.incremental_dedup.common import (
    ROOT, BAND, Monitor, exact_top1, metrics, normalize, sha_array, sha_file,
    source_manifest, write_json,
)
from baseline.dedup_extensions.memory import MemoryMonitor


def read(path):
    return json.loads(path.read_text())


def check_lock(run):
    lock = read(run / 'LOCK.json')
    assert lock['user_confirmed'] and lock['taus'] == [.85, .90]
    for path, digest in lock['source_sha256'].items():
        assert sha_file(ROOT / path) == digest, path
    for path, digest in lock['official_module_sha256'].items():
        assert sha_file(path) == digest, path
    for p in read(run / 'OFFICIAL_SOURCES.json')['patches']:
        for key in ['original', 'patched', 'patch']:
            assert sha_file(p[key]) == p[key + '_sha256']
    return lock


def prepare(run):
    run.mkdir(parents=True, exist_ok=False)
    cache = ROOT / '.cache/semantic_dedup_incremental' / run.name
    cache.mkdir(parents=True, exist_ok=False)
    calibration = ROOT / 'V100/semantic_dedup_incremental/20261112_laion_image_calibration_v1'
    data = read(calibration / 'DATA.json')
    source = source_manifest()
    for folder in ['baseline/dedup_extensions']:
        source.update({str(p.relative_to(ROOT)): sha_file(p) for p in (ROOT / folder).glob('*') if p.is_file()})
    jobs = [dict(name='ours', method='ours', parameter=2000)]
    jobs += [dict(name=f'semhash_m{m}', method='semhash', parameter=m) for m in [4, 8, 16]]
    jobs += [dict(name=f'semdedup_k{k}', method='semdedup', parameter=k)
             for k in [8000, 4000, 2000, 1000, 500, 250, 125, 64, 32, 16, 8, 4, 2, 1]]
    lock = dict(user_confirmed=True, authorization='2026-11-12: user approved both tau=.90 and .85 and starting LAION evaluation',
        dataset='LAION_IMAGE', taus=[.85, .90], batches=[100, 1000, 10000],
        top_c=[1, 2, 4, 8, 16, 32, 64], expansion_search=[64, 128, 256, 512, 1024],
        precision_gate=.999, warmups=2, repeats=5, cpus=list(range(8)), gpu=0,
        gpu_uuid='GPU-b784bec4-8a6c-c644-f478-271d959a084f', gpu_reserve_bytes=2 * 1024**3,
        configs_upper_bound=216, trials_upper_bound=1512, jobs=jobs, source_sha256=source,
        timing='host normalized FP32 Q to host complete flags; per-tau fresh queries; preparation separate',
        file_cache_policy='warm OS file cache; preloaded fixed S and host Q; no cache dropping',
        calibration_manifest_sha256=sha_file(calibration / 'DATA.json'),
        official_module_sha256={str(p):sha_file(p) for p in
            (ROOT / '.cache/semantic_dedup_incremental/20261111_baseline_integration/semdedup_patched').rglob('*.py')})
    write_json(run / 'LOCK.json', lock)
    official = read(ROOT / 'V100/semantic_dedup_incremental/20261111_semhash_skip_exact_v1/OFFICIAL_SOURCES.json')
    official['patches'] = [p for p in official['patches'] if 'semdedup' in p['patched']]
    write_json(run / 'OFFICIAL_SOURCES.json', official)
    shutil.copy2(ROOT / 'baseline/dedup_extensions/LAION_IMAGE_PROTOCOL.md', run / 'PROTOCOL.md')
    # Preserve pre-existing core modifications as an audit patch, without staging them.
    tracked = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    paths = [p for p in source if p in tracked]
    (run / 'WORKTREE_SOURCE.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD', '--', *paths], cwd=ROOT))
    snapshot = run / 'LOCAL_SOURCE_SNAPSHOT'
    for p in source:
        if p not in tracked and not p.startswith('baseline/dedup_extensions/laion_image_'):
            dst = snapshot / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / p, dst)
    write_json(run / 'DATA.json', dict(base_path=data['parts']['S']['vectors_path'],
        query_path=data['parts']['test_Q']['vectors_path'],
        base_sha256=data['parts']['S']['vectors_sha256'], query_sha256=data['parts']['test_Q']['vectors_sha256'],
        base_ids_path=data['parts']['S']['ids_path'], query_ids_path=data['parts']['test_Q']['ids_path'],
        base_ids_sha256=data['parts']['S']['ids_sha256'], query_ids_sha256=data['parts']['test_Q']['ids_sha256'],
        calibration_manifest=str(calibration / 'DATA.json'), reference_status='pending'))
    progress(run, 'prepared')


def reference(run):
    lock = check_lock(run)
    data = read(run / 'DATA.json')
    base, query = np.load(data['base_path']), np.load(data['query_path'])
    assert sha_array(base) == data['base_sha256'] and sha_array(query) == data['query_sha256']
    score32, witness32 = exact_top1(base, query)
    near = np.any(np.abs(score32.astype('f8')[:, None] - lock['taus']) <= BAND, axis=1)
    checked = near.copy(); checked[np.linspace(0, len(query)-1, 32, dtype='i8')] = True
    score, witness = score32.astype('f8'), witness32.copy()
    score[checked], witness[checked] = exact_top1(base, query[checked], 'float64', query_tile=32)
    assert np.max(np.abs(score[checked] - score32[checked])) < BAND
    sid, qid = np.load(data['base_ids_path']), np.load(data['query_ids_path'])
    assert sha_array(sid) == data['base_ids_sha256'] and sha_array(qid) == data['query_ids_sha256']
    truth = score[:, None] >= np.array(lock['taus'])
    path = ROOT / '.cache/semantic_dedup_incremental' / run.name / 'reference.npz'
    np.savez(path, score=score, score_fp32=score32, witness=witness, witness_fp32=witness32,
             truth=truth, taus=lock['taus'], fp64_checked=checked)
    with (run / 'REFERENCE.csv').open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['query_local_id', 'query_original_id', 'score_fp32', 'score', 'S_local_witness', 'S_original_witness', 'fp64_checked', 'delete_tau085', 'delete_tau090'])
        w.writerows(zip(range(len(query)), qid, score32, score, witness, sid[witness], checked.astype('i4'), truth[:, 0].astype('i4'), truth[:, 1].astype('i4')))
    data.update(reference_status='complete', reference_path=str(path), reference_sha256=sha_file(path),
        positives={str(tau): {str(b): int(truth[:b, i].sum()) for b in lock['batches']} for i, tau in enumerate(lock['taus'])},
        near_threshold=int(near.sum()), fp64_full_S_checked=int(checked.sum()),
        fp64_decision_changes=int(np.count_nonzero(truth != (score32.astype('f8')[:, None] >= lock['taus']))))
    write_json(run / 'DATA.json', data)


def validate(run, method):
    lock = check_lock(run)
    os.sched_setaffinity(0, set(lock['cpus']))
    rng = np.random.default_rng(100)
    base = normalize(rng.normal(size=(512, 512)))
    novel = normalize(rng.normal(size=(50, 512)))
    query = np.concatenate([base[:50], novel, novel])
    base = np.concatenate([base, base[:1]])
    expected = (query.astype('f8') @ base.astype('f8').T).max(1)
    checks = []
    cache = ROOT / '.cache/semantic_dedup_incremental' / run.name
    if method == 'semhash':
        from baseline.dedup_extensions.semhash_skip_exact import SkipExactSemHashRunner, validate_equivalence
        for m in [4, 8, 16]:
            runner = SkipExactSemHashRunner(base, m)
            for tau in lock['taus']:
                for ef in lock['expansion_search']:
                    flags, _, diag = runner.query(query, ef, tau)
                    native, _, nd = runner.query_original(query, ef, tau)
                    checks.append(dict(m=m, tau=tau, ef=ef, **validate_equivalence(flags, diag, native, nd),
                        **metrics(flags, expected >= tau)))
                    # Approximate search may miss true duplicates, including exact
                    # vector copies on a tiny low-M graph. Record FN; validate the
                    # adapter semantics without imposing an artificial recall=1.
                    assert not np.any(flags & (expected < tau))
                    assert flags.any() and not flags[50:].any()
            runner.assert_original_unchanged()
    elif method == 'semdedup':
        from baseline.dedup_extensions.retest_adapters import CachedSemDeDupRunner
        for k in [1, 4]:
            runner = CachedSemDeDupRunner(base, k, cache / f'validate_k{k}', iterations=5)
            for tau in lock['taus']:
                for q in [query, query[::-1].copy()]:
                    flags, _, diag = runner.query(q, tau)
                    checks.append(dict(k=k, tau=tau, **runner.audit(q, flags, diag, tau)))
                    assert np.array_equal(flags, (q.astype('f8') @ base.astype('f8').T).max(1) >= tau)
            assert runner.snapshot() == runner.fingerprint
    else:
        import torch
        from baseline.incremental_dedup.ours import OursRunner, verify_candidates
        x = torch.eye(4, device='cuda')
        flags, _, _ = verify_candidates(x, x[:2], torch.tensor([[-1, 4], [0, -1]], device='cuda'), .85)
        assert flags.tolist() == [False, False]
        runner = OursRunner(base, 'LAION', clusters=64, iterations=2)
        for batch in [100, 1000, 10000]:
            q = np.ascontiguousarray(query[np.arange(batch) % len(query)])
            for c in lock['top_c']:
                for tau in lock['taus']:
                    flags, _, raw = runner.query(q, c, tau)
                    ref, _, rr = runner.query(q, c, tau, reference=True)
                    assert torch.equal(raw[0], rr[0]) and torch.equal(raw[1], rr[1]) and np.array_equal(flags, ref)
                    checks.append(dict(batch=batch, top_c=c, tau=tau, reference_equal=True))
    write_json(run / f'{method}_VALIDATION.json', dict(status='passed', dimension=512, checks=checks,
        performance_measurements=False, Q_Q_duplicates_retained=True, S_duplicate_vectors_retained=True))


def flags_file(path, qids, flags, truth, diag):
    with gzip.open(path, 'xt', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['query_original_id', 'delete', 'reference', 'score', 'S_local_witness'])
        witness = diag.get('witness', np.full(len(flags), -1))
        w.writerows(zip(qids, flags.astype('i4'), truth.astype('i4'), diag['scores'], witness))


def worker(run, name):
    from baseline.dedup_extensions.worker import audit_diag
    lock = check_lock(run)
    job = next(j for j in lock['jobs'] if j['name'] == name)
    method = job['method']
    os.sched_setaffinity(0, set(lock['cpus']))
    out = run / name; out.mkdir(exist_ok=False)
    cache = ROOT / '.cache/semantic_dedup_incremental' / run.name / name
    cache.mkdir(parents=True, exist_ok=False)
    versions = {}
    for package in ['numpy','torch','faiss-gpu-cu12','semhash','vicinity','usearch']:
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: pass
    state = dict(status='building', job=job, pid=os.getpid(), configs=[], lock_sha256=sha_file(run / 'LOCK.json'),
        environment=dict(python=sys.version, executable=sys.executable, versions=versions,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), cpu_affinity=sorted(os.sched_getaffinity(0))))
    write_json(out / 'RESULTS.json', state)
    try:
        with Monitor(out / 'GPU.jsonl'), MemoryMonitor(out / 'RSS.jsonl'):
            data = read(run / 'DATA.json')
            start = time.perf_counter()
            base, query = np.load(data['base_path']), np.load(data['query_path'])
            load_s = time.perf_counter() - start
            assert sha_array(base) == data['base_sha256'] and sha_array(query) == data['query_sha256']
            assert sha_file(data['reference_path']) == data['reference_sha256']
            gt = np.load(data['reference_path']); assert np.array_equal(gt['taus'], lock['taus'])
            qids = np.load(data['query_ids_path'])
            start = time.perf_counter()
            if method == 'ours':
                from baseline.incremental_dedup.ours import OursRunner
                from baseline.incremental_dedup.measure import reload_index
                runner = OursRunner(base, 'LAION')
                prep_s = time.perf_counter() - start
                reload_info = reload_index(runner, cache)
                runner.preparation.update(reload_info)
                knobs = lock['top_c']
            elif method == 'semhash':
                from baseline.dedup_extensions.semhash_skip_exact import SkipExactSemHashRunner, validate_equivalence
                runner = SkipExactSemHashRunner(base, job['parameter'])
                prep_s = time.perf_counter() - start
                start = time.perf_counter()
                runner.instance.index.backend.index.save(str(cache / 'index.usearch'))
                runner.preparation.update(index_save_s=time.perf_counter()-start,
                    index_bytes=(cache / 'index.usearch').stat().st_size, index_sha256=sha_file(cache / 'index.usearch'))
                knobs = lock['expansion_search']
            else:
                from baseline.dedup_extensions.retest_adapters import CachedSemDeDupRunner
                from baseline.dedup_extensions.lowk_guard import preflight
                runner = CachedSemDeDupRunner(base, job['parameter'], cache / 'index')
                prep_s = time.perf_counter() - start
                knobs = [job['parameter']]
                np.savez_compressed(cache / 'partitions.npz', centers=runner.centers, labels=runner.labels)
            state.update(status='running', preparation=dict(**runner.preparation,
                host_data_load_s=load_s, constructor_wall_s=prep_s, fresh_preparation_s=load_s+prep_s))
            write_json(out / 'RESULTS.json', state)
            for ti, tau in enumerate(lock['taus']):
                for batch in lock['batches']:
                    q = np.ascontiguousarray(query[:batch]); truth = gt['truth'][:batch, ti]
                    for knob in knobs:
                        config = dict(batch=batch, knob=knob, tau=tau, status='validating', trials=[])
                        state['configs'].append(config); write_json(out / 'RESULTS.json', state)
                        stem = f't{int(round(tau*100))}_b{batch}_k{knob}'
                        if method == 'semdedup':
                            config['memory_preflight'] = preflight(runner, q, lock['gpu_reserve_bytes'])
                            if not config['memory_preflight']['fits']:
                                config['status'] = 'insufficient_memory'
                                write_json(out / 'RESULTS.json', state); continue
                        if method == 'semhash':
                            native, _, nd = runner.query_original(q, knob, tau)
                            flags_file(out / f'{stem}_native.csv.gz', qids[:batch], native, truth, nd)
                        for rep in range(-lock['warmups'], lock['repeats']):
                            print(name, tau, batch, knob, rep, flush=True)
                            if method == 'ours':
                                import torch
                                flags, elapsed, raw = runner.query(q, knob, tau)
                                diag = dict(scores=raw[2].cpu().numpy(), witness=raw[3].cpu().numpy())
                                if rep == -lock['warmups']:
                                    ref, _, rr = runner.query(q, knob, tau, reference=True)
                                    assert torch.equal(raw[0], rr[0]) and torch.equal(raw[1], rr[1]) and np.array_equal(flags, ref)
                                    config['validation'] = dict(reference_ids_scores_flags_equal=True)
                                    del rr
                                audit = audit_diag(base, q, flags, diag, tau)
                            elif method == 'semhash':
                                flags, elapsed, diag = runner.query(q, knob, tau)
                                audit = audit_diag(base, q, flags, diag, tau)
                                audit.update(validate_equivalence(flags, diag, native, nd))
                                assert runner.instance.index.backend.index.connectivity == job['parameter']
                                assert len(runner.instance.index.backend.index) == len(base)
                                runner.assert_original_unchanged()
                            else:
                                flags, elapsed, diag = runner.query(q, tau)
                                audit = runner.audit(q, flags, diag, tau) if rep == -lock['warmups'] else {}
                                if rep == -lock['warmups']:
                                    assert runner.snapshot() == runner.fingerprint
                                    config['validation'] = audit
                                config['workload'] = {k: diag[k] for k in ['touched_clusters', 'dense_matrix_entries']}
                            filename = f'{stem}_r{rep}.csv.gz'
                            flags_file(out / filename, qids[:batch], flags, truth, diag)
                            config['trials'].append(dict(rep=rep, warmup=rep<0, seconds=elapsed, qps=batch/elapsed,
                                **metrics(flags, truth), audit=audit, flags_file=filename, flags_sha256=sha_file(out / filename)))
                            write_json(out / 'RESULTS.json', state)
                        measured = [t for t in config['trials'] if not t['warmup']]
                        times = [t['seconds'] for t in measured]
                        recalls = [t['recall'] for t in measured]; precisions = [t['precision'] for t in measured]
                        config.update(status='complete', median_s=float(np.median(times)),
                            q1_s=float(np.quantile(times, .25)), q3_s=float(np.quantile(times, .75)),
                            qps=batch/float(np.median(times)), recall=float(np.median(recalls)) if None not in recalls else None,
                            recall_min=min(recalls) if None not in recalls else None, recall_max=max(recalls) if None not in recalls else None,
                            precision_min=min(precisions) if None not in precisions else None,
                            precision_gate_pass=all(p is not None and p>=lock['precision_gate'] for p in precisions))
                        write_json(out / 'RESULTS.json', state)
            if method == 'semdedup': assert runner.snapshot() == runner.fingerprint
            state['cpu_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            check_lock(run)
            state['status'] = 'complete'
    except BaseException:
        state.update(status='failed', traceback=traceback.format_exc()); raise
    finally:
        write_json(out / 'RESULTS.json', state)


def progress(run, status, job=None, error=None):
    completed = skipped = trials = 0
    for p in run.glob('*/RESULTS.json'):
        r = read(p)
        completed += sum(c['status']=='complete' for c in r['configs'])
        skipped += sum(c['status']=='insufficient_memory' for c in r['configs'])
        trials += sum(len(c['trials']) for c in r['configs'])
    write_json(run / 'PROGRESS.json', dict(status=status, job=job, completed=completed,
        skipped=skipped, total=216, trials=trials, updated_unix=time.time(), error=error))
    (run / 'PROGRESS.md').write_text('# LAION 图片→图片双阈值评测\n\n'
        f'状态：{status}；当前任务：{job}。\n\n完成配置：{completed}/216；显存跳过：{skipped}；含预热调用：{trials}。\n\n'
        'S=900K，Q=100/1000/10000，tau=0.85/0.90；2预热+5正式；各方法串行。\n'
        '两阈值共用历史索引，分别独立查询计时；构建单列。结果分别作图。\n'
        + (f'\n错误：{error}\n' if error else ''))


def queue(run):
    lock = check_lock(run)
    cache = ROOT / '.cache/semantic_dedup_incremental' / run.name
    handle = (cache / 'queue.lock').open('w'); fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def execute(name, method, args):
        while method != 'semhash':
            occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
            if lock['gpu_uuid'] not in occupied: break
            progress(run, 'waiting_for_gpu', name); time.sleep(15)
        cmd = ['bash', 'baseline/dedup_extensions/run.sh', lock['gpu_uuid'], method,
               '-B', '-m', 'baseline.dedup_extensions.laion_image_run', '--run', str(run), *args]
        logfile = cache / f'{name}.log'
        if logfile.exists(): logfile = cache / f'{name}_retry_{time.time_ns()}.log'
        with logfile.open('xb') as log:
            p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write_json(cache / f'{name}_PROCESS.json', dict(pid=p.pid, command=cmd, logfile=str(logfile)))
            while p.poll() is None:
                progress(run, 'running', name); time.sleep(15)
        with logfile.open('rb') as src, gzip.open(run / f'{logfile.stem}.log.gz', 'wb') as dst: shutil.copyfileobj(src, dst)
        if p.returncode: raise RuntimeError(f'{name} failed: {logfile}')
    try:
        if read(run / 'DATA.json')['reference_status'] != 'complete':
            execute('reference', 'ours', ['--action', 'reference'])
        for method in ['ours', 'semhash', 'semdedup']:
            if not (run / f'{method}_VALIDATION.json').exists():
                execute(f'validate_{method}', method, ['--action', 'validate', '--method', method])
            assert read(run / f'{method}_VALIDATION.json')['status'] == 'passed'
        for job in lock['jobs']:
            prior = run / job['name'] / 'RESULTS.json'
            if prior.exists():
                if read(prior)['status']=='complete': continue
                raise RuntimeError(f'Preserved unfinished worker requires inspection: {prior}')
            execute(job['name'], job['method'], ['--action', 'worker', '--job', job['name']])
        progress(run, 'auditing_and_plotting')
        subprocess.run([str(ROOT / '.conda/envs/TCR/bin/python'), '-B', '-m',
            'baseline.dedup_extensions.laion_image_report', '--run', str(run)], cwd=ROOT, check=True)
        progress(run, 'complete')
    except BaseException:
        progress(run, 'failed', error=traceback.format_exc()); raise
    try:
        if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip():
            raise RuntimeError('Existing staged files: preserve them and defer automatic sync')
        subprocess.run(['git','add','--',str(run.relative_to(ROOT))],cwd=ROOT,check=True)
        subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
        subprocess.run(['git','commit','-m','Complete LAION image-only dual-threshold evaluation',
            '-m','Audit all saved query decisions against full-S labels; report independently timed tau=.85/.90 curves, quality gates and preparation costs.'],cwd=ROOT,check=True)
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        pushed=subprocess.run(['git','push'],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        write_json(cache/'GIT_SYNC_FINAL.json',dict(status='pushed' if pushed.returncode==0 else 'local_commit_only',commit=commit,output=pushed.stdout))
    except BaseException: write_json(cache / 'GIT_SYNC_FINAL.json', dict(status='failed', traceback=traceback.format_exc()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--action', choices=['prepare', 'reference', 'validate', 'worker', 'queue'], required=True)
    p.add_argument('--method', choices=['ours', 'semhash', 'semdedup'])
    p.add_argument('--job')
    a = p.parse_args(); run = a.run.resolve()
    if a.action == 'validate': validate(run, a.method)
    elif a.action == 'worker': worker(run, a.job)
    else: globals()[a.action](run)
