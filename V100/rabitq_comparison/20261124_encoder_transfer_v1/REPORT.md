# 编码器接入当前查询kernel：结果

四组都固定我们的2000簇分区。cuVS两组仅使用原生量化，解包、因子转换后接我们的内积评分kernel。全部使用首次准备的索引，公共t的后两次输出未用于择优查询。

## Recall≥0.95最快实测点

| 数据集 | batch | 方法 | top_c | 实际Recall | QPS |
|---|---:|---|---:|---:|---:|
| SIFT | 1000 | ScaNN+FP16 (no quantization) | 32 | 0.95020 | 944,619 |
| SIFT | 1000 | ScaNN+TCR-RaBitQ | 40 | 0.95720 | 815,086 |
| SIFT | 1000 | ScaNN+cuVS-RaBitQ (per-vector t) | 40 | 0.95760 | 814,839 |
| SIFT | 1000 | ScaNN+cuVS-RaBitQ (shared t) | 56 | 0.95390 | 712,815 |
| SIFT | 10000 | ScaNN+FP16 (no quantization) | 32 | 0.95579 | 2,366,729 |
| SIFT | 10000 | ScaNN+TCR-RaBitQ | 40 | 0.96050 | 1,722,312 |
| SIFT | 10000 | ScaNN+cuVS-RaBitQ (per-vector t) | 40 | 0.96010 | 1,725,369 |
| SIFT | 10000 | ScaNN+cuVS-RaBitQ (shared t) | 56 | 0.95354 | 1,353,163 |
| T2I | 1000 | ScaNN+FP16 (no quantization) | 48 | 0.96120 | 409,311 |
| T2I | 1000 | ScaNN+TCR-RaBitQ | 48 | 0.95270 | 335,296 |
| T2I | 1000 | ScaNN+cuVS-RaBitQ (per-vector t) | 48 | 0.95290 | 332,647 |
| T2I | 1000 | ScaNN+cuVS-RaBitQ (shared t) | 64 | 0.95340 | 300,519 |
| T2I | 10000 | ScaNN+FP16 (no quantization) | 48 | 0.95789 | 912,927 |
| T2I | 10000 | ScaNN+TCR-RaBitQ | 56 | 0.95647 | 643,656 |
| T2I | 10000 | ScaNN+cuVS-RaBitQ (per-vector t) | 56 | 0.95627 | 647,068 |
| T2I | 10000 | ScaNN+cuVS-RaBitQ (shared t) | 80 | 0.95545 | 484,105 |

## 准备成本（均值±样本标准差）

| 数据集 | 方法 | 秒 |
|---|---|---:|
| SIFT | ScaNN+FP16 (no quantization) | 0.005043 ± 0.001342 |
| SIFT | ScaNN+TCR-RaBitQ | 0.615036 ± 0.116906 |
| SIFT | ScaNN+cuVS-RaBitQ (per-vector t) | 0.174994 ± 0.004485 |
| SIFT | ScaNN+cuVS-RaBitQ (shared t) | 0.234321 ± 0.149151 |
| T2I | ScaNN+FP16 (no quantization) | 0.011601 ± 0.006734 |
| T2I | ScaNN+TCR-RaBitQ | 0.612108 ± 0.178139 |
| T2I | ScaNN+cuVS-RaBitQ (per-vector t) | 0.263491 ± 0.044206 |
| T2I | ScaNN+cuVS-RaBitQ (shared t) | 0.152301 ± 0.000917 |

## 计时与解释

- 查询为GPU常驻FP32输入至GPU top10，包含转换/旋转、选簇、动态工作区、任务组织、扫描和合并；不含IO/共同归一化/传输/GT/JIT/构建。2次预热＋3×3平均，反序复核的全部组保留，不删除长尾点。
- 准备包含原生旋转和编码、GPU解包、因子转换、重排及静态context；共享排序/context费用对每方法各计一次。均不含聚类。
- 相同候选诊断在各JSON的diagnostics中；正式曲线各自原生路由，成员差异另存routing_vs_tcr。所有25档原始点均保存，图仅裁剪显示范围，无外推。
- cuVS两组保留各自旋转/候选搜索策略，结果不能只归因于tensor化或t搜索。这里没有使用cuVS的LUT16筛选；内积参数适配也不能等同原生cuVS的L2搜索。
- 常驻字节见JSON storage，为各方法独立所需张量大小；四表示同进程共存的显存占用不能充当单方法峰值。
- 小规模正确性及全规模逐预算production_equal、因子审计、原始数据/GT哈希核验保存；随机样本对误差仅为辅助指标。
