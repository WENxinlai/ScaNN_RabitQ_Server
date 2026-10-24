"""Locked end-to-end formal sweep; all methods consume identical host FP32 Q."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import statistics
import time
import traceback
import numpy as np
from baseline.incremental_dedup.common import (Monitor, metrics, sha_array, sha_file, source_manifest, write_json)


def save_flags(path, ids, flags, truth, score=None, witness=None):
    with path.open('x') as f:
        w = csv.writer(f, lineterminator='\n')
        header = ['query_row_id', 'delete', 'reference']
        arrays = [ids, flags.astype('i4'), truth.astype('i4')]
        if score is not None:
            header += ['score', 'witness_id']; arrays += [score, witness]
        w.writerow(header); w.writerows(zip(*arrays))


def native_query_audit(folder, qids, query, base, pred, tau, output):
    import pandas as pd
    pieces = []
    for path in sorted((folder / 'native/pairwise_results').glob('*.parquet')):
        df = pd.read_parquet(path, filters=[('id', '>=', len(base))])
        if len(df):
            df['cluster'] = int(path.stem.split('_')[-1]); pieces.append(df)
    frame = pd.concat(pieces)
    assert len(frame) == len(qids) and frame['id'].is_unique and set(frame['id']) == set(qids)
    frame = frame.set_index('id').loc[qids]
    scores = frame.cosine_sim_score.to_numpy()
    witness = frame.max_id.to_numpy()
    assert scores.dtype == np.float32
    assert np.array_equal(pred, scores >= tau)
    lookup = {int(qid): i for i, qid in enumerate(qids)}
    errors = []
    exact = []
    for i, wid in enumerate(witness):
        v = base[int(wid)] if 0 <= wid < len(base) else query[lookup[int(wid)]]
        score = float(np.dot(query[i].astype('f8'), v.astype('f8')))
        exact.append(score)
        if scores[i] > 0:
            errors.append(abs(score - float(scores[i])))
    assert max(errors, default=0) < 3e-6
    frame['original_vector_fp64_score'] = exact
    frame.to_csv(output, index=True, lineterminator='\n')
    return dict(status='passed', queries_present_once=len(qids), max_score_error=max(errors, default=0),
                deleted_query_witnesses=int((pred & (witness >= len(base))).sum()))


def reload_index(runner, cache):
    import torch
    from baseline.query_kernels.context import QueryIndexContext
    names = ['p', 'centers', 'codes', 'scales', 'norms', 'ids', 'assignments']
    start = time.perf_counter()
    cpu = {name: getattr(runner.b, name).cpu() for name in names}
    hashes = {name: sha_array(x.numpy()) for name, x in cpu.items()}
    path = cache / 'ours_index.pt'
    torch.save(cpu, path)
    write_s = time.perf_counter() - start
    del cpu
    runner.context = None
    for name in names:
        delattr(runner.b, name)
    torch.cuda.empty_cache(); torch.cuda.synchronize()
    start = time.perf_counter()
    loaded = torch.load(path, map_location='cpu', weights_only=True)
    for name, value in loaded.items():
        setattr(runner.b, name, value.cuda())
    torch.cuda.synchronize(); load_s = time.perf_counter() - start
    assert all(sha_array(value.numpy()) == hashes[name] for name, value in loaded.items())
    del loaded
    start = time.perf_counter()
    runner.context = QueryIndexContext(runner.b.assignments, runner.b.ids, runner.b.args.clusters)
    torch.cuda.synchronize(); context_s = time.perf_counter() - start
    return dict(index_write_s=write_s, index_load_and_upload_s=load_s, loaded_context_s=context_s,
                index_tensor_sha256=hashes, index_file_bytes=path.stat().st_size, reload_hashes_equal=True)


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['LAION', 'T2I', 'SIFT'], required=True)
    p.add_argument('--method', choices=['ours', 'nemo'], required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--resume-archive', type=Path, help='Preserve an interrupted NeMo attempt here; repeat its incomplete configs')
    a = p.parse_args()
    lock = json.loads((a.run / 'LOCK.json').read_text()); assert lock['user_confirmed']
    data = json.loads((a.run / a.dataset / 'data/DATA.json').read_text()); assert data['status']=='complete'
    cache = Path(data['cache']); out = a.run / a.dataset / a.method
    attempt = ''
    if a.resume_archive:
        assert a.method == 'nemo', 'Only interrupted NeMo jobs support resume'
        r = json.loads((out / 'RESULTS.json').read_text())
        assert r['status'] != 'complete' and r['lock'] == lock
        assert r['data_manifest_sha256'] == sha_file(a.run / a.dataset / 'data/DATA.json')
        archive = a.resume_archive / a.dataset / a.method
        archive.mkdir(parents=True, exist_ok=False)
        shutil.copy2(out / 'RESULTS.json', archive / 'RESULTS.json')
        complete = [c for c in r['configs'] if c['status'] == 'complete']
        keep = {f'b{c["batch"]}_k{c["knob"]}_r{t["rep"]}{suffix}.csv'
                for c in complete for t in c['trials'] for suffix in ['', '_scores']}
        for path in out.iterdir():
            if path.name == 'GPU.jsonl' or (path.suffix == '.csv' and path.name not in keep):
                shutil.move(str(path), str(archive / path.name))
        attempt = '_resume_' + str(time.time_ns())
        r.update(status='running', configs=complete)
        r.setdefault('resumptions', []).append(dict(archive=str(archive), attempt=attempt,
            started_unix=time.time(), source_sha256=source_manifest(),
            policy='Completed configs retained; incomplete configs archived and repeated with fresh warmups'))
    else:
        out.mkdir(parents=True, exist_ok=False)
        r = dict(status='running', dataset=a.dataset, method=a.method, source_sha256=source_manifest(),
                 data_manifest_sha256=sha_file(a.run / a.dataset / 'data/DATA.json'), lock=lock, configs=[])
    client = None
    r['pid'] = os.getpid()
    try:
        with Monitor(out / 'GPU.jsonl'):
            query = np.load(cache / 'query.npy'); ids = np.load(cache / 'query_ids.npy')
            truth = np.load(cache / 'reference.npz')['truth']
            assert sha_array(query)==data['query_sha256'] and sha_array(ids)==data['query_id_sha256']
            start = time.perf_counter(); base = np.load(data['base_path'])
            base_load_s = time.perf_counter()-start
            assert sha_array(base)==data['base_sha256']
            tau = lock['tau'][a.dataset]
            if a.method == 'ours':
                from baseline.incremental_dedup.ours import OursRunner
                runner = OursRunner(base, a.dataset)
                r['preparation'] = dict(base_host_load_s=base_load_s, **runner.preparation)
                r['preparation'].update(reload_index(runner, cache))
                r['preparation']['fresh_start_s'] = sum(r['preparation'][k] for k in
                    ['base_host_load_s','init_including_import_jit_upload_s','build_s','static_context_s'])
                knobs = lock['top_c']
            else:
                from baseline.incremental_dedup.nemo_native import init_ray, write_embeddings, execute
                start = time.perf_counter(); client = init_ray(a.run.name + a.dataset + '_formal' + attempt)
                init_s = time.perf_counter()-start
                start = time.perf_counter()
                history = cache / ('nemo_history' + attempt)
                write_embeddings(history, base, np.arange(len(base), dtype='i8'), 0)
                write_s = time.perf_counter()-start
                preparation = dict(base_host_load_s=base_load_s, ray_initialization_s=init_s,
                    history_serialization_s=write_s, fresh_start_s=base_load_s+init_s+write_s)
                if attempt:
                    r['resumptions'][-1]['recovery_preparation'] = preparation
                else:
                    r['preparation'] = preparation
                knobs = lock['n_clusters']
            write_json(out / 'RESULTS.json', r)
            for entry in data['batches']:
                if entry['status'] != 'ready':
                    continue
                batch = entry['requested']; q = np.ascontiguousarray(query[:batch]); qids = ids[:batch]
                for knob in knobs:
                    if any(c['batch']==batch and c['knob']==knob and c['status']=='complete' for c in r['configs']):
                        continue
                    config = dict(batch=batch, knob=knob, tau=tau, trials=[], status='running')
                    r['configs'].append(config)
                    print(a.dataset, a.method, batch, knob, flush=True)
                    diagnostic = None
                    for rep in range(-lock['warmups'], lock['repeats']):
                        stem = f'b{batch}_k{knob}_r{rep}'
                        if a.method == 'ours':
                            pred, seconds, diag = runner.query(q, knob, tau)
                            candidate_ids, approx, scores, witness = diag
                            score_cpu, witness_cpu = scores.cpu().numpy(), witness.cpu().numpy()
                            if diagnostic is None:
                                diagnostic = (candidate_ids.clone(), approx.clone(), pred.copy())
                            else:
                                assert torch.equal(candidate_ids, diagnostic[0])
                                assert torch.equal(approx, diagnostic[1])
                                assert np.array_equal(pred, diagnostic[2])
                            valid = (candidate_ids>=0)&(candidate_ids<len(base))
                            audit = dict(invalid_candidates_filtered=int((~valid).sum()), repeat_decisions_equal=True)
                            save_flags(out / (stem+'.csv'), qids, pred, truth[:batch], score_cpu, witness_cpu)
                        else:
                            folder = cache / 'nemo_trials' / (stem + attempt)
                            pred, _, seconds, _ = execute(history, q, len(base)+qids, folder,
                                clusters=knob, batch=lock['pairwise_batch_size'][a.dataset], tau=tau)
                            save_flags(out / (stem+'.csv'), qids, pred, truth[:batch])
                            audit = native_query_audit(folder, len(base)+qids, q, base, pred, tau, out / (stem+'_scores.csv'))
                        trial = dict(rep=rep, warmup=rep<0, seconds=seconds, qps=batch/seconds,
                                     **metrics(pred, truth[:batch]), audit=audit)
                        config['trials'].append(trial)
                        write_json(out / 'RESULTS.json', r)
                        if a.method == 'nemo':
                            # Only this newly created trial's reproducible intermediates.
                            # All flags, Q scores, quality, timings and audit are already durable.
                            assert folder.parent == cache / 'nemo_trials'
                            assert folder.name == stem + attempt and not folder.is_symlink()
                            shutil.rmtree(folder)
                            trial['own_intermediate_parquet_removed_after_audit'] = True
                    measured = [x for x in config['trials'] if not x['warmup']]
                    times = [x['seconds'] for x in measured]
                    config.update(status='complete', median_s=statistics.median(times),
                        q1_s=float(np.quantile(times,.25)), q3_s=float(np.quantile(times,.75)),
                        median_qps=batch/statistics.median(times),
                        recall_min=min(x['recall'] for x in measured) if measured[0]['recall'] is not None else None,
                        recall_max=max(x['recall'] for x in measured) if measured[0]['recall'] is not None else None,
                        recall_median=statistics.median(x['recall'] for x in measured) if measured[0]['recall'] is not None else None,
                        precision_min=min(x['precision'] for x in measured) if all(x['precision'] is not None for x in measured) else None)
                    if a.method == 'ours':
                        # Reference compatibility and separate stage diagnosis never enter main samples.
                        expected, _, ref = runner.query(q, knob, tau, reference=True)
                        assert torch.equal(ref[0], diagnostic[0]) and torch.equal(ref[1], diagnostic[1])
                        assert np.array_equal(expected, diagnostic[2])
                        config['reference_compatibility'] = 'IDs, approximate scores and decisions exactly equal'
                        runner.query(q, knob, tau, profile=True)
                        config['separate_event_diagnosis'] = runner.last_profile
                        del ref, diag, diagnostic
                    write_json(out / 'RESULTS.json', r)
            r['status'] = 'complete'
    except BaseException:
        r.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        if client is not None:
            import ray
            ray.shutdown(); client.stop()
        write_json(out / 'RESULTS.json', r)


if __name__ == '__main__':
    main()
