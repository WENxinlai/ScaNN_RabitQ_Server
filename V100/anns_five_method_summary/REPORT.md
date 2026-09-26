# 五方法 QPS–Recall 汇总

图 `QPS_RECALL_5METHODS.png` 汇总 Ours、CAGRA、GGNN、GANNS 和 BANG 的 1M 查询结果。
每个子图按 batch=1000/10000 展示；横轴为 `recall@10`，纵轴为 QPS，刻度统一为 k。
图中只保留各方法已测点的 Pareto 前沿，不补画 faint raw points，也不把失败点当作零 QPS。

BANG 的 SIFT 曲线使用 `/home/lwx/V100/anns_bang/` 正式结果；T2I/LAION 使用 `/home/lwx/V100/anns_bang_capacity/` 的 2L 候选容量扩展复测。
两轮原始测量均保留为 JSON；capacity 复测是独立 fresh build，不与正式三次 build 的建索引均值混合。
完整来源路径、SHA256 和每个子图的可见点数见 `SOURCES.json` 与 `VALIDATION.json`。
