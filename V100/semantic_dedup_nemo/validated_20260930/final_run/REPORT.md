# 跨数据集静态阈值去重：验证版结果

1M base + 10K独立query；单张V100物理GPU1；每方法每数据集3次fresh构建。正式数据均通过既有ANNS归一化数组hash校验。

**NeMo cross-dataset adapter** 实际调用安装版原生KMeans配置、IdentifyDuplicatesStage与TextDuplicatesRemovalStage；query→base簇内GEMM与单进程调度为跨库适配。未测未经修改的Ray原生self-dedup工作流。

**旧formal目录的初稿结果已退役。** SIFT读取器错误已修复；Ours现用FP32原向量精确验证候选；增加了删除ID、保留ID/embedding写出及共同E2E计时。

## 主要时间与质量（均值）

| 数据集/阈值 | 方法 | 构建s | 搜索+验证s | E2E s ± std | GT正例 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| LAION/0.4 | Ours | 49.167 | 3.631 | 57.405 ± 0.253 | 428 | 1.00000 | 1.00000 |
| LAION/0.4 | NeMo cross-dataset adapter | 34.526 | 0.104 | 39.212 ± 0.677 | 428 | 1.00000 | 0.06698 |
| T2I/0.6 | Ours | 26.662 | 2.755 | 31.133 ± 5.112 | 164 | 1.00000 | 1.00000 |
| T2I/0.6 | NeMo cross-dataset adapter | 15.167 | 0.404 | 16.805 ± 0.294 | 164 | 1.00000 | 0.57927 |
| SIFT/0.95 | Ours | 30.901 | 3.044 | 34.754 ± 0.755 | 2685 | 1.00000 | 1.00000 |
| SIFT/0.95 | NeMo cross-dataset adapter | 8.633 | 0.468 | 10.008 ± 0.115 | 2685 | 1.00000 | 0.77256 |

E2E从读取已有embedding文件计至过滤后的query embedding写出（文件关闭），含归一化/H2D/构建/精确验证/D2H/过滤；不含GT、JIT/import、事后审计。每阈值E2E为共享前缀加本阈值过滤写出。OS文件缓存不清空，非冷盘实验。

## 全部阈值与去重一致性

| 数据集 | 阈值 | GT正例 | Ours Recall | NeMo Recall | 两方法删除集合Jaccard（三次均值） |
|---|---:|---:|---:|---:|---:|
| LAION | 0.3 | 9962 | 1.00000 | 0.09908 | 0.09908 |
| LAION | 0.4 | 428 | 1.00000 | 0.06698 | 0.06698 |
| LAION | 0.5 | 0 | N/A | N/A | N/A |
| LAION | 0.6 | 0 | N/A | N/A | N/A |
| LAION | 0.9 | 0 | N/A | N/A | N/A |
| LAION | 0.95 | 0 | N/A | N/A | N/A |
| LAION | 0.98 | 0 | N/A | N/A | N/A |
| LAION | 0.99 | 0 | N/A | N/A | N/A |
| T2I | 0.5 | 7167 | 1.00000 | 0.67002 | 0.67002 |
| T2I | 0.6 | 164 | 1.00000 | 0.57927 | 0.57927 |
| T2I | 0.7 | 1 | 1.00000 | 1.00000 | 1.00000 |
| T2I | 0.8 | 0 | N/A | N/A | N/A |
| T2I | 0.9 | 0 | N/A | N/A | N/A |
| T2I | 0.95 | 0 | N/A | N/A | N/A |
| T2I | 0.98 | 0 | N/A | N/A | N/A |
| SIFT | 0.85 | 9917 | 1.00000 | 0.97086 | 0.97086 |
| SIFT | 0.9 | 7801 | 1.00000 | 0.84203 | 0.84203 |
| SIFT | 0.95 | 2685 | 1.00000 | 0.77256 | 0.77256 |
| SIFT | 0.98 | 636 | 1.00000 | 0.79403 | 0.79403 |
| SIFT | 0.99 | 203 | 1.00000 | 0.84401 | 0.84401 |

## 结论的适用范围

- 高阈值下T2I/LAION无正例时，recall/F1及空删除集合Jaccard标N/A，不解读为100%准确。低阈值是向量阈值匹配诊断，不等于人工语义重复；SIFT也仅是向量阈值测试。
- Ours使用top_c=2000、100候选和精确验证；NeMo跨库适配只比较query所属单簇的base。可比较各自方案的时间/质量，但不是等召回速度比；当前Ours全簇预算不是最佳速度调参。
- 两方法过滤仅影响query，base完全保留；未测query-query、自去重或增量插入。
- 三次重复、全部每query分数与witness保存在同目录CSV；完整保留embedding和Parquet在JSON的outputs路径（.cache下，不入Git）。
- 启动前GPU快照显示物理GPU1空闲，六组方法由串行suite执行；未保存全程竞争进程监控。其他GPU有任务，共享主机I/O/CPU干扰未完全隔离，均值与三次离散程度须一起报告。
- 本轮在NeMo兼容环境调用Ours batched+fused路径，不能直接替换之前TCR环境中的ANN建索引性能表。
- 原始JSON含计时边界、软件版本、源码SHA256（包括现有未提交内核）、GPU UUID及GT审计；部署环境相关CUDA库由run.sh显式加载。


## 本轮结论与验证

- 本轮已测20个数据集/阈值组合中，Ours三次重复的去重决策均与精确GT一致，FP/FN均为0；其中10个组合无GT正例，仅证明没有错误删除，不能用于召回质量结论。
- NeMo单簇适配路径在本轮配置下耗时更短，但有正例的多数阈值发生漏检。当前Ours全簇配置尚未取得E2E加速优势，下一步需比较相近检测召回下的耗时。
- T2I Ours三次E2E（tau=.60）为36.905/29.317/27.177秒，波动较大，报告保留三次均值与标准差，不挑最快一次。
- 独立检查见CONTRACT_TEST.log：fvecs位解释、cross-only语义、阈值边界、原生过滤、原生聚类路由和分块GEMM对齐稠密masked oracle。
- 保存产物审计见OUTPUT_AUDIT.json：120组阈值的删除ID与保留ID/embedding逐元素通过；180000条query分数重算指标通过，当前源码SHA256与测量记录一致。


## GT核对与后续比较

- T2I既有cosine GT与本轮精确top1 ID完全一致；重测原因是补齐候选精确验证、NeMo原生阶段和共同E2E，GT本身不要求重新跑搜索。
- LAION历史GT与新GT有24个top1 ID不同，已确认对应原始embedding逐元素相同，所有已测阈值决策不变，见LAION_GT_TIE_AUDIT.json。
- 全部阈值结果见SUMMARY.csv；逐次删除集合一致性见CONSISTENCY.csv。决策一致率可能被大量负例抬高，主要结合GT正例数、召回率和删除集合Jaccard解释。
- 下一阶段应先确认质量目标，再扫描两方法预算并在相近检测召回下比较E2E；本轮不额外修改预算或选取未测点。
