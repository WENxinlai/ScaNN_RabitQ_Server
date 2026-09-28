# 五方法 QPS–Recall 汇总

图 `QPS_RECALL_5METHODS.png` 汇总 Ours、CAGRA、GGNN、GANNS 和 BANG 的 1M 查询结果。T2I/LAION 的 GANNS 使用本轮扩大搜索预算后的实测结果，SIFT 保留原正式结果。
每个子图按 batch=1000/10000 展示；横轴为 `recall@10`，纵轴为 QPS，刻度统一为 k。
图中只保留各方法已测点的 Pareto 前沿，不补画 faint raw points，也不把失败点当作零 QPS。

BANG 的 SIFT 曲线使用 `/home/lwx/V100/anns_bang_complete/SIFT_pq100_Lbuild200_R64/SIFT_COMPLETE.json` 的单索引完整扫描，T2I 使用 `/home/lwx/V100/anns_bang_complete/` 单索引完整扫描，LAION 使用 `/home/lwx/V100/anns_bang_high_quality/LAION_pq256_Lbuild200_R64/RESULT.json` 的 PQ256 单索引完整扫描。
各轮原始测量均保留为 JSON；BANG 的不同 PQ 配置和 fresh build 不混合为同一条曲线。
完整来源路径、SHA256 和每个子图的可见点数见 `SOURCES.json` 与 `VALIDATION.json`。
论文风格版本为 `QPS_RECALL_5METHODS_PUBLICATION.png`：纵轴采用对数尺度，方法使用独立 marker/线型，图例置于顶部，仍只绘制实测 Pareto 点。
