# [5] NeMo Curator：Semantic Deduplication

**类型与来源：** NVIDIA 官方软件文档，非研究论文。[官方页面](https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/semdedup)；本次访问日期为 2026-11-28，页面标记 `Latest · v1.4.0 (26.09)`。本地原资料为 [URL 文件](../resources/05_NeMo_Curator.url)。

**一句话概括：** 将 SemDeDup 的嵌入、聚类、簇内相似度计算与重复数据移除组织成可执行的数据处理流程。

- **Motivation｜动机：** 识别文字不同但含义相近的内容，补充精确字符串匹配和模糊去重。（How It Works）
- **Idea / contribution｜实现思路：** 文档生成 embedding 后，经 K-means 分簇，在簇内比较 cosine similarity，再按阈值识别并移除重复项。Pairwise 只允许排序更早的样本作候选；即使某候选随后被删除，它仍可参与判定。`eps=0.1` 对应相似度阈值 `1-eps=0.9`。（How It Works；How Pairwise chooses duplicates）
- **Experiment｜材料提供的证据：** 页面提供流程示例、配置和五向量判重例子；所读页面未给出受控性能对照表。`pairwise_batch_size` 控制分块工作区，不能由示例配置推导加速倍数。（Quick Start；Control Pairwise memory and precision）

**总结：** 这份资料适合引用为语义去重的工程实现依据。版本化参数与本地实验所用版本应分别记录。
