"""Native-library partition adapters; keep native initialization semantics explicit."""


def cuvs_balanced(x, k, iterations):
    import cupy as cp
    from cuvs.cluster import kmeans
    params = kmeans.KMeansParams(n_clusters=k, hierarchical=True,
        hierarchical_n_iters=iterations, metric='sqeuclidean')
    result = kmeans.fit(params, x)
    centers = cp.asarray(result[0])
    labels, _ = kmeans.predict(params, x, centers)
    labels = cp.asarray(labels).astype(cp.int64)
    order = cp.argsort(labels)
    counts = cp.bincount(labels, minlength=k)
    return centers, labels, order, counts, dict(method='balanced',
        implementation='native_cuvs_hierarchical', iterations_parameter=iterations,
        initialization='native hierarchical; no external initial centers',
        n_iter_note='API n_iter is hierarchical iteration parameter, not comparable Lloyd convergence count')


def faiss_cpu(x, initial, spherical=False, iterations=100, threads=8):
    import faiss
    faiss.omp_set_num_threads(threads)
    model = faiss.Kmeans(x.shape[1], len(initial), niter=iterations, nredo=1,
        spherical=spherical, gpu=False, seed=100,
        max_points_per_centroid=len(x), min_points_per_centroid=1)
    model.train(x, init_centroids=initial.copy())
    _, labels = model.index.search(x, 1)
    return model.centroids.copy(), labels[:, 0], dict(version=faiss.__version__,
        implementation='faiss_cpu', spherical=spherical, iterations=len(model.iteration_stats))
