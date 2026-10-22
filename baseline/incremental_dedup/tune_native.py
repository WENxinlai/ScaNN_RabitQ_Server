"""Official full-S calibration workflow and isolated pairwise batch calibration.

The pairwise sweep uses 16 size-quantile clusters from the official calibration
clustering. It is not an end-to-end method benchmark and never uses test queries.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import time
import traceback
import numpy as np
from baseline.incremental_dedup.common import ROOT, Monitor, metrics, source_manifest, write_json
from baseline.incremental_dedup.nemo_native import init_ray, write_embeddings, execute


def main():
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    import ray
    from nemo_curator.stages.deduplication.semantic.pairwise import PairwiseCosineSimilarityStage
    from nemo_curator.stages.deduplication.semantic.pairwise_io import ClusterWiseFilePartitioningStage
    from nemo_curator.stages.deduplication.semantic.ranking import RankingStrategy
    from nemo_curator.tasks import EmptyTask
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--tau', type=float, required=True, help='Provisional calibration-only threshold')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cal = json.loads((args.calibration / 'CALIBRATION.json').read_text())
    data = Path(cal['cache'])
    cache = data / args.output.name
    cache.mkdir(exist_ok=False)
    r = dict(status='running', phase='native_calibration_not_formal', dataset=cal['dataset'],
             calibration_tau=args.tau, source_sha256=source_manifest(), raw_pairwise=[],
             calibration_base_sha256=cal['base_sha256'], calibration_query_sha256=cal['calibration_sha256'])
    write_json(args.output / 'NATIVE_CALIBRATION.json', r)
    client = None
    try:
        with Monitor(args.output / 'GPU.jsonl'):
            client = init_ray(args.output.parent.name + args.output.name + cal['dataset'])
            base = np.load(data / 'base.npy', mmap_mode='r')
            qraw = np.load(data / 'calibration.npy')
            selection = np.load(data / f'calibration_tau_{args.tau:g}.npz')
            batch_q = 1000 if len(selection['ids']) >= 1000 else 100
            if len(selection['ids']) < batch_q:
                raise ValueError('Calibration cannot form an approved batch size')
            selected_ids = selection['ids'][:batch_q]
            selected_truth = selection['truth'][:batch_q]
            query = np.ascontiguousarray(qraw[selection['positions'][:batch_q]])
            qids = len(base) + selected_ids
            start = time.perf_counter()
            write_embeddings(cache / 'history', base, np.arange(len(base), dtype='i8'), 0)
            r['initial_history_serialization_s'] = time.perf_counter() - start
            flags, _, elapsed, _ = execute(cache / 'history', query, qids, cache / 'full',
                                          clusters=2000, batch=1024, tau=args.tau)
            r.update(full_workflow_completed=True, actual_calibration_q=len(query),
                     single_calibration_workflow_s=elapsed,
                     quality=metrics(flags, selected_truth))
            with (args.output / 'CALIBRATION_DECISIONS.csv').open('w') as f:
                w = csv.writer(f, lineterminator='\n'); w.writerow(['query_row_id', 'delete', 'reference'])
                w.writerows(zip(selected_ids, flags.astype('i4'), selected_truth.astype('i4')))
            # Official partitioning, not a custom cross-only candidate set.
            partition = ClusterWiseFilePartitioningStage(str(cache / 'full/native/kmeans_results'))
            partition.setup()
            tasks = partition.process(EmptyTask())
            sizes = np.array([sum(pq.read_metadata(f).num_rows for f in task.data) for task in tasks])
            order = np.argsort(sizes, kind='stable')
            positions = np.unique(np.linspace(0, len(tasks) - 1, 16, dtype=int))
            chosen = [tasks[order[i]] for i in positions]
            r['cluster_size_quantiles'] = {str(v): float(np.quantile(sizes, v)) for v in [0, .5, .9, .99, 1]}
            r['pairwise_calibration_clusters'] = [dict(cluster=int(t._metadata['centroid_id']),
                rows=int(sizes[order[i]])) for t, i in zip(chosen, positions)]
            r['pairwise_timing_scope'] = '16 size-quantile clusters, official stage.process including read/sort/FP32 comparison/write; excludes Ray and kmeans; not E2E'
            ranking = RankingStrategy.metadata_based(['source', 'id'], ascending=[True, True])
            reference = {}
            for batch in [512, 1024, 2048, 4096]:
                samples = []
                errors = []
                for rep in range(-2, 5):
                    out = cache / f'pairwise_b{batch}_r{rep}'
                    out.mkdir()
                    stage = PairwiseCosineSimilarityStage(id_field='id', embedding_field='embeddings',
                        output_path=str(out), ranking_strategy=ranking, pairwise_batch_size=batch,
                        embedding_dim=query.shape[1], verbose=False)
                    torch.cuda.synchronize(); start = time.perf_counter()
                    outputs = [stage.process(task) for task in chosen]
                    torch.cuda.synchronize(); seconds = time.perf_counter() - start
                    if rep >= 0:
                        samples.append(seconds)
                    # Every replay recomputes; audit scores after timing.
                    for task, result in zip(chosen, outputs):
                        df = pd.concat([pd.read_parquet(f) for f in result.data]).sort_values('id')
                        cluster = int(task._metadata['centroid_id'])
                        ids, scores = df['id'].to_numpy(), df['cosine_sim_score'].to_numpy()
                        assert scores.dtype == np.float32
                        if cluster not in reference:
                            reference[cluster] = ids.copy(), scores.copy()
                        expected_ids, expected = reference[cluster]
                        assert np.array_equal(ids, expected_ids)
                        error = float(np.max(np.abs(scores - expected)))
                        assert error < 3e-6
                        errors.append(error)
                r['raw_pairwise'].append(dict(pairwise_batch_size=batch, seconds=samples,
                    median_s=statistics.median(samples), q1_s=float(np.quantile(samples, .25)),
                    q3_s=float(np.quantile(samples, .75)), max_score_error=max(errors)))
                write_json(args.output / 'NATIVE_CALIBRATION.json', r)
            best = min(r['raw_pairwise'], key=lambda row: row['median_s'])
            r.update(status='complete', proposed_pairwise_batch_size=best['pairwise_batch_size'],
                     selection_note='Calibration proposal only; formal threshold and batch size require user lock.', cache=str(cache))
    except BaseException:
        r.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        ray.shutdown()
        if client is not None:
            client.stop()
        write_json(args.output / 'NATIVE_CALIBRATION.json', r)


if __name__ == '__main__':
    main()
