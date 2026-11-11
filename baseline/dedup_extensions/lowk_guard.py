"""Read-only size preflight; no change to native dense comparison or timed query."""
import numpy as np


def estimate(sizes, query_counts, dimension, free_bytes, reserve_bytes):
    touched = np.flatnonzero(query_counts)
    combined = sizes[touched].astype('int64') + query_counts[touched]
    n = int(combined.max())
    # Original pairwise matrix and torch.triu copy coexist. Include vectors,
    # max values/indices and a separate workspace/fragmentation reserve.
    matrices = 8*n*n
    auxiliary = 4*n*dimension + 12*n
    required = matrices + auxiliary + reserve_bytes
    return dict(fits=required <= free_bytes, max_history_cluster=int(max(sizes)),
                max_touched_history_cluster=int(sizes[touched].max()),
                max_combined_cluster=n, touched_clusters=len(touched),
                two_dense_matrices_bytes=matrices, auxiliary_estimate_bytes=auxiliary,
                reserve_bytes=int(reserve_bytes), required_bytes=int(required),
                free_bytes=int(free_bytes),
                dense_matrix_entries=sum(int(x)**2 for x in combined),
                rule='two FP32 dense matrices + vectors/reduction + reserve <= free VRAM; conservative estimate')


def preflight(runner, query, reserve_bytes):
    import torch
    _, labels = runner.kmeans.index.search(query, 1)
    counts = np.bincount(labels.ravel(), minlength=runner.clusters)
    sizes = np.array([len(vectors) for _, vectors in runner.partitions])
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    report = estimate(sizes, counts, query.shape[1], free, reserve_bytes)
    report['total_bytes'] = total
    report['history_cluster_sizes'] = sizes.tolist()
    report['query_cluster_counts'] = counts.tolist()
    return report
