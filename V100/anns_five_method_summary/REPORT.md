# 五方法 QPS–Recall 汇总

图 `QPS_RECALL_5METHODS.png` 汇总 Ours、CAGRA、GGNN、GANNS 和 BANG 的 1M 查询结果。
每个子图按 batch=1000/10000 展示；横轴为 `recall@10`，纵轴为 QPS，刻度统一为 k。
图中只保留各方法已测点的 Pareto 前沿，不补画 faint raw points，也不把失败点当作零 QPS。

BANG 使用 `/home/lwx/V100/anns_bang/` 的正式评测结果，因此 T2I 的 0.86–0.90 点可见。
`anns_bang_capacity/` 是后续 2L 候选容量扩展复测，来自另一轮 fresh build，未与正式曲线拼接。
完整来源路径、SHA256 和每个子图的可见点数见 `SOURCES.json` 与 `VALIDATION.json`。
