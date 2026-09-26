# BANG T2I 同一索引完整 QPS–Recall 扫描

固定同一份 fresh DiskANN graph/PQ 索引，使用 parent capacity=512 扫描全部 16 个 L；batch=1000 和 batch=10000 均覆盖低、中、高搜索预算，没有重复 CPU DiskANN 建图。所有点的 graph/PQ 文件哈希一致；后续扫描直接加载 `index/T2I/`。

|Batch|有效点|失败点|Recall范围|
|---:|---:|---:|---:|
|1000|16|0|0.79130–0.99610|
|10000|16|0|0.78197–0.99572|

两个 batch 均有 16 个原始点，覆盖 Recall 约 0.78–0.996；汇总图只显示 Pareto 前沿，但原始点全部保存在 JSON。batch=1000 的完整容量补测原始记录见 `T2I_supplement_floor512_b1000_all.json`；此前三个点的补测记录仍保留为 `T2I_supplement_floor512_b1000.json`。batch=10000 补测记录见 `T2I_supplement_floor512.json`；持久索引清单见 `INDEX_MANIFEST.json`。
