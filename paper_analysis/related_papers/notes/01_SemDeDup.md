# [1] SemDeDup：用语义去重降低预训练数据冗余

**论文：** *SemDeDup: Data-efficient learning at web-scale through semantic deduplication*。Amro Abbas、Kushal Tirumala、Dániel Simig、Surya Ganguli、Ari S. Morcos，2023。
**阅读版本：** [本地 PDF](../papers/01_SemDeDup.pdf)，arXiv:2303.09540v3，2023-03-22，34 页；另有 [ICLR 2023 Workshop 版本](https://openreview.net/pdf/969b1838ea8ccb4ffbeda9f958828f04656dba03.pdf)。以下章节和页码均对应本地 arXiv 版。

**一句话：** 利用预训练表示找出字面或像素不同、内容却高度相似的样本，减少预训练中反复学习相同信息的成本。

- **Motivation｜为什么做：** 网页数据即使经过精确去重，仍含裁剪图、模板化文本等语义重复；逐对比较整个数据集又需要平方级计算，因此需要可扩展的语义去重方法。（§1、§3，PDF pp. 2–4）
- **Idea / contribution｜怎么做：** 用 CLIP 图像编码或 OPT 文本编码生成向量，先做 k-means，再在簇内计算两两余弦相似度。默认优先保留远离中心的样本；具体伪代码按该顺序计算每条样本与**所有更早样本**的最大相似度，超过 `1−ε` 则删除，并非只与最终保留集比较。簇大小近似均衡时，簇内比较量由 `O(N²)` 降为 `O(N²/K)`；图像去重判定不使用 caption。（§3，PDF p. 4；Table A7，PDF p. 24）
- **Experiment｜怎样验证：** 主要在 LAION-440M 上训练 CLIP ViT-B/16，固定 32 epochs，评估 24 个常规零样本任务和 6 个 OOD 任务。保留 50% 数据时，训练迭代数减半，ImageNet top-1 从 **68.74% 变为 68.27%**；24 任务平均准确率从 **54.12% 升至 54.59%**。另在 C4 上训练 125M/1.3B OPT，以困惑度验证文本场景的数据效率。（§4.1、§4.4、§5；Table 4，PDF p. 12）

**总结与原文边界：** 这篇论文建立了“语义去重可提高训练数据效率”的证据。作者明确指出簇内搜索可能遗漏跨簇重复；附录的重复检出率以邻近 20 个簇估计分母，并非全库精确或人工语义 ground truth。（§6.1、Appendix A.2，PDF pp. 10、18）

**阅读范围：** 正文 §1、§3–7；附录 A.1–A.2、Table A7。上述实验数值为作者报告，本次未复跑。
