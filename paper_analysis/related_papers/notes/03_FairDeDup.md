# [3] FairDeDup：去重时兼顾保留数据的群体代表性

**论文：** *FairDeDup: Detecting and Mitigating Vision-Language Fairness Disparities in Semantic Dataset Deduplication*。Eric Slyman、Stefan Lee、Scott Cohen、Kushal Kafle，CVPR 2024，pp. 13905–13916。
**阅读版本：** [本地 PDF](../papers/03_FairDeDup.pdf)，CVF 开放版，12 页；首页说明正文与录用版本相同。以下采用 PDF 页码，正文印刷页码从 13905 开始。

**一句话：** 语义去重保留哪一个样本也会影响模型公平性；FairDeDup 用用户指定的敏感概念引导代表样本选择。

- **Motivation｜为什么做：** 既有去重研究主要观察平均任务性能，但相近的平均准确率可能掩盖不同人群的表现差异。删掉语义重复样本时，原有社会偏差可能被进一步放大。（§1、§3，PDF pp. 1–3）
- **Idea / contribution｜怎么做：** 沿用 CLIP 表示、k-means 分簇和相似度阈值邻域，把“优先保留远离中心的样本”改成公平性导向选择：用文本提示构造敏感概念原型，跟踪每簇已保留样本与原型的平均相似度，再从重复邻域中保留最接近当前代表不足概念的样本。主实验使用 110 个年龄、性别、肤色、种族及族裔交叉概念。（§3.2、§4.1，PDF pp. 4–5）
- **Experiment｜怎样验证：** 从 LAION-400M 实际下载 375M 图文对，分别用全量数据和两种去重后的 50% 数据训练 CLIP ViT-B/16，均训练 16 epochs。除常规分类/检索，还在 FACET 测群体 recall 差距，在 FairFace 测检索代表性偏斜。SemDeDup 与 FairDeDup 的 ImageNet top-5 均为 **89.7%**（全量 **89.9%**）；FACET 最差类别性别差距从 SemDeDup 的 **0.346** 降至 **0.298**。（§4–5；Tables 1–3，PDF pp. 5–7）

**总结与原文边界：** 贡献在于把公平性纳入去重的样本保留规则，并用下游模型验证。作者报告性别、肤色/种族上的改善，但年龄相关指标结果混合；原型受编码模型偏差影响，逐簇处理也限制跨簇的代表性平衡。（§5–6.1，PDF pp. 7–8）

**阅读范围：** 正文 §3–6.1，Figs. 2–3、Tables 1–4，并核对首页题名及版本。上述实验数值为作者报告，本次未复跑。
