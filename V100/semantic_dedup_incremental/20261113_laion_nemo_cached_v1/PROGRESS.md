# LAION NeMo固定历史聚类复用

状态：waiting_for_prerequisite；当前K：None；完成0/84配置；显存跳过0；含预热调用0。

官方S-only KMeans一次构建；Q路由到固定簇；官方分块比较；tau=[0.85, 0.9]，Q100/1000/10000。
正式GPU0串行，等待前置队列结束；各K构建单列，2预热+5正式。
