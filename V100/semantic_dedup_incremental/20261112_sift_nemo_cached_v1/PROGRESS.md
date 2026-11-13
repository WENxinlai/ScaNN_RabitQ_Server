# SIFT NeMo固定历史聚类复用

状态：failed；当前K：None；完成3/42配置；显存跳过0；含预热调用21。

官方S-only KMeans一次构建；Q路由到固定簇；官方分块比较；tau=.95，Q100/1000/10000。
正式GPU0串行，等待LAION队列结束；各K构建单列，2预热+5正式。

Traceback (most recent call last):
  File "/home/lwx/baseline/dedup_extensions/nemo_cached_run.py", line 156, in queue
    if child.returncode:raise RuntimeError(f'K={k} failed; see {logpath}')
RuntimeError: K=4000 failed; see /home/lwx/.cache/semantic_dedup_incremental/20261112_sift_nemo_cached_v1/nemo_k4000.log
