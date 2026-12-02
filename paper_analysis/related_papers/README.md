# 参考文献阅读笔记

首批整理日期：2026-11-28。当时盘点为 **11 篇论文 PDF、1 份 SemHash README 和 1 个 NeMo Curator 文档链接**，对应下列 13 份笔记。沿用原截图编号，原列表没有 [7]；原下载说明写“10 篇”，本次盘点另包含 Hitcher，未改动原始资料。

每篇采用“核心一句话 → Motivation → Idea / contribution → Experiment → 总结与适用范围”的结构。笔记以本地 PDF 为主要依据，关键结论附章节、图表或 PDF 页码；官方出版页用于核对书目信息。PDF 页码从文件第一页起计，与期刊/会议印刷页码可能不同。

## 1. 语义去重与实现基础

| 编号 | 笔记 | 核心阅读问题 |
|---|---|---|
| [1] | [SemDeDup](notes/01_SemDeDup.md) | 如何用嵌入和簇内比较识别语义重复，减少训练数据？ |
| [2] | [D4](notes/02_D4.md) | 去重后，如何进一步选择更有多样性的训练文本？ |
| [3] | [FairDeDup](notes/03_FairDeDup.md) | 重复样本中保留哪一条，会如何影响群体代表性？ |
| [4] | [SoftDedup](notes/04_SoftDedup.md) | 能否通过改变采样频率，减少硬删除的信息损失？ |
| [5] | [NeMo Curator 官方文档](notes/05_NeMo_Curator.md) | 如何把嵌入、聚类、簇内比较和移除组织成工程流程？ |
| [6] | [SemHash 软件资料](notes/06_SemHash.md) | 如何用可替换的嵌入和近邻检索后端支持集合内与跨集合去重？ |

## 2. 量化与 GPU 检索

| 编号 | 笔记 | 核心阅读问题 |
|---|---|---|
| [8] | [ScaNN / Anisotropic Vector Quantization](notes/08_ScaNN_AVQ.md) | 为什么量化误差应更重视高内积候选？ |
| [9] | [RaBitQ](notes/09_RaBitQ.md) | 如何用每维 1 bit 的随机量化构造带误差界的估计？ |
| [10] | [Extended RaBitQ](notes/10_Extended_RaBitQ.md) | 如何用多 bit 编码和逐步细化评分改善空间–精度权衡？ |
| [11] | [Billion-scale similarity search with GPUs / Faiss](notes/11_Faiss_GPU.md) | 如何组织 GPU 上的距离计算、k-selection 和压缩索引？ |
| [12] | [CAGRA](notes/12_CAGRA.md) | 如何把图构建和图搜索组织成适合 GPU 的并行工作？ |
| [13] | [Jasper](notes/13_Jasper.md) | 如何在 GPU 图索引中结合压缩表示、异步访存与更新？ |
| [14] | [Hitcher](notes/14_Hitcher.md) | 如何按簇聚合查询并调整访问顺序，以复用数据访问？ |

## 3. 合并阅读时的区别

- **去重后的训练效果**：SemDeDup、D4、FairDeDup、SoftDedup 主要用下游模型效果和训练成本支持论点；其指标与重复样本对检出率、ANN Recall 不同。SoftDedup 的核心是 n-gram commonness 重采样。
- **表示与检索算法**：AVQ 研究与高内积相关的量化损失；RaBitQ 系列研究可分析、可调精度的压缩估计。原版 RaBitQ 的搜索实验含原向量精排，Extended RaBitQ 的主实验使用多 bit 编码而不读取原向量精排。
- **系统执行方式**：Faiss GPU、CAGRA、Jasper、Hitcher 分别从选择算子、图并行、压缩及更新、簇级数据复用组织检索。各自硬件、数据规模、召回定义和计时边界随笔记记录，论文中的倍数不直接转写为本项目结论。
- **软件资料**：NeMo 与 SemHash 单独标为文档/软件；示例、README 性能陈述与论文受控实验分别描述。

以上是按各篇已读内容做的主题归纳，不构成整个领域的完整综述，也不据此宣称本项目的新颖性。各向异性量化目标、粗分区路由质量、ANN 检索和去重后的训练收益属于不同证据层次，后续论文写作应分别建立联系。

## 4. 来源、版本与使用范围

- [SOURCES.json](SOURCES.json) 记录本地资料 SHA-256、PDF 页数、官方来源 URL、笔记对应关系及技能安装指纹。原 PDF/README 快照保持原样；Git 只收录新笔记与来源元数据。
- 本地 PDF 的版本优先于“最新预印本”。RaBitQ / Extended RaBitQ 首页的出版模板占位信息不作为真实年份；Faiss 本地文件是 2017 年预印本，不能使用 2021 年期刊排版页码定位它；Jasper 的本地预印本与占位出版信息在单篇中说明。
- 阅读范围见各篇末尾。笔记覆盖动机、方法和实验，并按需核对附录；没有逐步重证所有数学证明，没有复跑论文实验。NeMo 依据本次访问页面，SemHash 依据已有本地 README 快照。
- 本批笔记由 AI 辅助阅读与整理，关键数字和条件已回查原文。本次未启动新的性能评测；项目自身数据继续记录在 [experiment_results.md](../experiment_results.md)，迭代记录在 [version_evolution.md](../version_evolution.md)。
- 技能安装详情见 [skills_installation.md](../skills_installation.md)。`paper_plan.md` 保留为空，本轮先完成用户指定的技能安装与文献笔记。


## 5. 后续增补：快速聚类（2026-12-02）

| 编号 | 笔记 | 核心阅读问题 |
|---|---|---|
| [16] | [E-means详细精读](notes/16_Emeans.md) | 如何用EMA、步长调度、簇复活及经验参数公式减少k-means遍历次数？ |

以用户提供的[44页v1论文](papers/16_Emeans.pdf)为依据，方法部分详细拆解，实验数字按v1记录；与官网v2和当前代码分开。官方源码已下载至`software/faiss_e_means/`，MIT许可、固定快照和下载归档指纹见SOURCES.json；未安装或运行实验。该笔记另讨论与本项目各向异性分区的区别，以及V100与论文H100实现的适配边界。
