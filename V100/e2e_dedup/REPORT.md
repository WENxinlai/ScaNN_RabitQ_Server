# W3 同模态静态跨集合去重

固定历史库S，独立Q只检测相对于S的重复；不插入Q、不做Q–Q去重。主计时为主存FP32 query到主存去重标记及保留ID，含精确余弦核验和传输。
以下只统计正反序各5次均已完成的配置。完整队列状态见QUEUE_STATUS.json。

当前完整配置数：90。原始逐次结果：runs/*/RAW.csv；逐查询判定：runs/*/*_DECISIONS.csv.gz；来源哈希：SOURCES.json。

|数据集|Q|tau|方法|duplicate recall≥0.95的最快实测QPS|实际recall|
|---|---:|---:|---|---:|---:|
|SIFT|100|0.95|ours|109828.4|1.000000|
|SIFT|100|0.95|original|98918.3|0.972222|
|SIFT|1000|0.95|ours|684438.8|0.970833|
|SIFT|1000|0.95|original|613829.2|0.962500|
|SIFT|10000|0.95|ours|1885557.5|0.978399|
|SIFT|10000|0.95|original|1741295.7|0.972439|

索引准备单独计时且每索引仅一次，见BUILD_COMPARISON.csv与各BUILD.json；一次性任务总耗时为build_s+对应median_s。
常驻量包含自有方法用于精确核验的FP32原向量；NeMo分区与SemHash原向量常驻CPU，不将CPU存储误计成GPU索引。
NeMo为已审计的固定S跨集合适配，保留官方簇内全pairwise路径（含S–S计算）。低K可能很慢，保留真实结果和失败记录。
SemHash保留原生文本记录精确匹配和1000候选扩展；k_init是首次请求数，不是全程候选上限。
GIST零向量cosine规定为0；NeMo聚类排除零向量再映射回原ID，对正阈值重复判定等价。
未使用V100/polished；所有方法统一严格Pareto筛选，直线连点，不平滑、不外推。
