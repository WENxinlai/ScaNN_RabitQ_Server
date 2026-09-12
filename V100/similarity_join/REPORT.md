# GPU kNN self-join：首轮实验分析

> 2026-09-12 状态更新：本目录为已运行的探索性 self-join 记录，**不作为用户当前 ANNS 验收结果**。用户要求先确认新口径，只比较 Ours/CAGRA/GGNN，并分别评估建索引耗时及查询 QPS–Recall（0.85–0.99）。原探索实验的 query 来源、GT、计时和扫描范围均与原 benchmark 有差异；下述数值仅描述该探索设置，不能推广到目标 ANNS 场景。方案审查见 [ANNS_PROTOCOL_REVIEW.md](../../baseline/ANNS_PROTOCOL_REVIEW.md)。未启动新口径实验。旧报告的部分汇总/图链接尚未生成或未更新，不代表完整验收交付。

## 实验回答什么问题

本轮把“查询 QPS”推进到“从头建立索引，并给整个数据库生成 kNN 图”的应用口径。
任务为单张 V100 上的 directed cosine kNN self-join，k=10；每条 base 向量
查询全部选定 base，排除自身 ID，最终生成 CPU 内存中的 N×10 int32 邻居图。
batch=1,000 和 10,000 都覆盖全部 N 条查询，不改变查询集合。

T2I 在这里是 base→base，自连接没有沿用原来的跨模态 OOD 查询分布。本轮结论
不能替代 query.public.100K→base 的 OOD 检索结论，也不是 NeMo 去重实验结果。

原始数据在各数据集目录的 JSON；[10,000 batch 汇总](SUMMARY_batch10000.md)
由脚本从已完成记录生成。每个目录还提供查询吞吐和总耗时的 PNG/PDF 曲线。
实验方法和命令见 [协议](../../baseline/SIMILARITY_JOIN.md)。

用户明确要求的 graph-based 查询对比图：
[100k PNG](GRAPH_QPS_RECALL_100000.png) / [PDF](GRAPH_QPS_RECALL_100000.pdf)，
[1M PNG](GRAPH_QPS_RECALL_1000000.png) / [PDF](GRAPH_QPS_RECALL_1000000.pdf)。
行分别为 SIFT/T2I，列分别为 batch1000/10000；曲线为 Ours、CAGRA degree32/64、
GGNN。这里 QPS 包含完整搜索及 host 输出，不含建索引；没有把 NN-Descent 的
邻接表提取吞吐混入查询 QPS 图。各目录的三面板图另外比较包含 NN-Descent 的
端到端构图吞吐和总时间。

## 已验证的实现与比较方式

- cuVS 26.02 的 CAGRA 与 NN-Descent 已在现有 `cuvs_env` 上运行。CAGRA 使用
  NN-Descent 建初始图，测试最终 degree=32/64、初始 degree=64/128；搜索
  `itopk_size=32/64/128/256`。这是有限参数扫描，未穷尽 CAGRA 的其他 builder。
- NN-Descent 直接产生候选邻居图，随后提取、计算候选的精确距离、去掉自身及重复
  ID 并选择 top-10。其“join”阶段是图输出整理，不能解释为查询引擎的 QPS。
- IVF-Flat 作为已集成的关联对照；brute-force 在 100k 上给出精确整图对照。
- GGNN 使用作者当前 Python 包0.9.0（固定源码 commit，见协议），k_build=32、
  tau_build=0.5、两次 refinement，搜索 tau=0.2–2.0、max_iterations=400。
  它有独立查询阶段，能够直接进入 QPS 图；本轮未做穷尽式参数优化。
- Ours 真正重新调用根目录 `scann_indexing.py` 聚类，再执行 RaBitQ 量化、重排和
  根目录 `integration_copy.py` 的 CUDA 搜索。未把既有缓存当作免费的索引。
- 核心代码仅做运行适配：移除 GPU 6 与 sm_86 硬编码，并增加 k=11 模板供 k=10
  self-join 去自身。没有更改 AVQ 目标、量化公式、距离估计公式或 top-c 搜索策略。

所有方法使用相同的归一化 FP32 base，并核对数据 hash。抽样 2,048 条 base 查询，
使用全选定 base 的 FP32 精确内积 top-10 作为 GT，关闭 TF32。报告严格 ID Recall，
另给 2e-6 内积容差下的距离质量以观察近似等距情况。每个配置最后一次运行的完整图检查了
自身边、重复邻居、越界 ID 和形状。原外部查询 GT 不参与新实验。

`build + join` 从已驻留 GPU 的归一化数据开始，包含建索引和最终 host 图，排除
文件 IO、初始预处理/传输、JIT、GT 和验证；这些附加阶段在日志中分别记录。
Build 为一次测量，join 为 warm-up 后三次完整运行的中位数，Recall 取最后一次的图；
不能当作统计显著性研究。服务器不是独占机器，运行期间其他 CPU 任务仍可能影响墙钟计时。
部分短查询配置存在明显计时波动，例如 T2I 100k CAGRA degree32、batch=10,000、
itopk=32 的三次 join 为约 0.286、0.212、0.096 s。本轮保留全部原始时间，未删除
慢样本；小幅吞吐差别需要更多重复和机器隔离后再下结论。数量级的建索引差距与
这些短时波动是不同问题。

## 100k 规模观察

以下均为 batch=10,000；按 Recall≥0.95 从已有点中选择最低总耗时，括号为实际
抽样 Recall。不同方法实际 Recall 不同，不做插值速度比。

| 数据集 | 方法 | Build (s) | 全库 join (s) | 总计 (s) | Recall@10 |
|---|---|---:|---:|---:|---:|
| SIFT 100k | Ours | 42.314 | 0.147 | 42.462 | 0.97808 |
| SIFT 100k | CAGRA degree32 | 2.214 | 0.058 | 2.273 | 0.99883 |
| SIFT 100k | NN-Descent degree32 | 1.434 | 0.034 | 1.468 | 1.00000 |
| SIFT 100k | GGNN degree32 | 1.059 | 0.058 | 1.117 | 0.99658 |
| SIFT 100k | cuVS IVF-Flat | 0.476 | 0.188 | 0.664 | 0.95225 |
| SIFT 100k | cuVS brute-force | 0.033 | 0.445 | 0.478 | 1.00000 |
| T2I 100k | Ours | 36.660 | 0.161 | 36.822 | 0.97339 |
| T2I 100k | CAGRA degree64 | 2.913 | 0.179 | 3.093 | 1.00000 |
| T2I 100k | NN-Descent degree32 | 1.565 | 0.046 | 1.611 | 0.99990 |
| T2I 100k | GGNN degree32 | 3.282 | 0.128 | 3.410 | 0.95732 |
| T2I 100k | cuVS IVF-Flat | 0.519 | 0.307 | 0.825 | 0.97314 |
| T2I 100k | cuVS brute-force | 0.031 | 0.705 | 0.736 | 1.00000 |

这里 Ours 的聚类分别耗时 42.061 s 和 36.270 s，是建索引成本的主体。
T2I 100k 上，在相近 Recall≈0.973 时，Ours 的 join 比 IVF-Flat 快约 1.90 倍；
但一次性完整 self-join 的总时间明显落后。SIFT 100k 的当前扫描最高 Recall≈0.98877，
未达到 0.99；T2I 100k 达到约 0.99473。不能仅扩大探测数就假定一定达到任意召回。

100k 规模上，精确 brute-force 的一次性总耗时小于本轮 CAGRA/NN-Descent/Ours，
说明建立近似索引不一定能在只生成一次图的小规模任务上回本。这不意味着它在任意
更大规模也最快；精确全量自连接的计算量随 N² 增长。

## 百万规模观察

以下取 batch=10,000、满足 Recall≥0.95 的最低总耗时点，仍不代表严格等召回。

| 方法 | Build (s) | 全库 join (s) | 总计 (s) | Recall@10 |
|---|---:|---:|---:|---:|
| Ours | 226.937 | 2.206 | 229.144 | 0.95317 |
| CAGRA degree32 | 18.152 | 1.167 | 19.318 | 0.99189 |
| NN-Descent degree32 | 14.994 | 0.424 | 15.418 | 0.99946 |
| GGNN degree32 | 13.409 | 0.762 | 14.171 | 0.98994 |
| cuVS IVF-Flat | 2.160 | 10.512 | 12.672 | 0.96489 |

Ours 聚类耗时 225.500 s；当前探测扫描的最高 Recall≈0.98535，未达到 0.99。
查询阶段在上述近似召回区间比 IVF-Flat 快，但 CAGRA 在更高 Recall 下仍更快。
因此百万 SIFT 也没有显示 Ours 对 CAGRA 的查询或一次性端到端优势。

T2I 1M 的相同筛选口径：

| 方法 | Build (s) | 全库 join (s) | 总计 (s) | Recall@10 |
|---|---:|---:|---:|---:|
| Ours | 240.429 | 2.262 | 242.690 | 0.97236 |
| CAGRA degree32 | 20.164 | 1.047 | 21.211 | 0.98579 |
| NN-Descent degree32 | 18.714 | 0.490 | 19.204 | 0.99980 |
| cuVS IVF-Flat | 3.428 | 8.167 | 11.595 | 0.97197 |

T2I 1M 上 Ours 聚类 237.714 s；相近 Recall≈0.972 时，查询比 IVF-Flat 快约
3.61 倍，但 CAGRA 在更高 Recall 下仍更快。Ours 当前最高 Recall≈0.99312，
与百万 SIFT 的召回范围不同，不能将一个数据集的饱和值推广到另一个。

## 方法差异与下一步研究判断

Ours 把同簇查询聚集起来共享量化编码读取，使用 WMMA 批量评分；CAGRA 使用
可导航图完成近邻搜索；NN-Descent 直接迭代改善所有点的邻居集合。最后一种形式
非常贴近“一次性产出 kNN 图”的目标，不能只拿其建图阶段与我们的查询阶段比较。

当前数据支持的判断是：大 batch 下相对 IVF-Flat 的查询优势仍可能存在，但
**尚不能把旧的 QPS 优势直接扩展为 GPU self-join 的端到端优势**。本轮 100k/百万规模
结果中，主要限制已从查询转移到 PyTorch 聚类。函数内部逐簇 Python 循环和多个
小规模线性求解是后续值得 profiling 的对象；本轮没有做算子级归因或实现优化。

RaBitQ 编码提供较紧凑的索引表示，但本任务同时保留全库向量作为查询集，并产生
同样大小的最终邻居图。`code_storage_bytes` 及辅助张量字节数不能当成 peak GPU
memory，也不能据此声称已经证明 self-join 的整体内存优势。

建议的后续验证按问题分开：

1. 先优化/消融建索引阶段：在同一数据与召回目标下，测 GPU 聚类实现、AVQ 分区
   与普通分区对总成本和覆盖率的贡献。
2. 保留真正的跨集合 OOD join：T2I text queries→image base，补入 CAGRA，并统一
   度量和计时。该工作负载与本轮 base self-join 不同。
3. 研究高召回差距时分开测候选覆盖、量化估计与 FP16 运算，不把饱和全部归因于
   单一因素；本轮已排除“沿用外部 query ground truth”这一混杂项。
4. 做 NeMo Curator 对比前，明确阈值、保留规则和去重决策指标。Fixed-k 图不保证
   枚举阈值内的全部相似对；如果目标只是判断是否存在重复，所需输出又与枚举全图不同。

为满足用户明确提出的多种 graph-based baseline 的 QPS–Recall 验收，另接入
GGNN 作者实现；Tagore 暂列后续候选。cuVS 原始 API、作者仓库和 NeMo 文档链接
均保留在实验协议中。调研图中的 CLOVER “RT-Cores” 标注需要修正：CLOVER
本身是面向低维空间、特别是 3D 的精确方法，也在 V100 上评估；它与 RT-core
方法作比较，并非依赖 RT-core。本轮未将其作为 128/200 维向量任务的主 baseline。
