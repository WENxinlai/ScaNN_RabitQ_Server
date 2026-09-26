# BANG T2I 同一索引完整 QPS–Recall 扫描

固定同一份 fresh DiskANN graph/PQ 索引，原始扫描使用 `max(L+120,2L)`。batch=10000 的 L=96/160/192 初次扫描触发容量保护，随后在同一索引上以 parent capacity=512 补测成功。
所有点的 graph/PQ 文件哈希一致；后续扫描直接加载 `index/T2I/`，不重复 CPU DiskANN 构建。

|Batch|有效点|失败点|Recall范围|
|---:|---:|---:|---:|
|1000|16|0|0.79130–0.99610|
|10000|16|0|0.78197–0.99572|

补测点（同一索引，parent capacity=512）：

|L|Recall@10|QPS|
|---:|---:|---:|
|96|0.96175|47856.55|
|160|0.97803|28428.70|
|192|0.98268|23798.91|

完整 32 个原始点见 `T2I.json`；supplement 原始记录见 `T2I_supplement_floor512.json`；持久索引清单见 `INDEX_MANIFEST.json`。
