# [4] SoftDedup：保留样本，通过采样权重降低重复内容影响

**论文：** *SoftDedup: an Efficient Data Reweighting Method for Speeding Up Language Model Pre-training*。Nan He、Weichen Xiong、Hanwen Liu、Yi Liao、Lei Ding、Kai Zhang、Guohua Tang、Xiao Han、Wei Yang。
**发表与版本：** [ACL 2024 Long Papers](https://aclanthology.org/2024.acl-long.220/)，pp. 4011–4022；[本地 PDF](../papers/04_SoftDedup.pdf) 为 ACL Anthology 版本，12 页。以下采用 PDF 页码。

**一句话：** 不把样本硬分成“保留/删除”，而是根据内容在语料中的常见程度调整采样频率，减少信息损失。

- **Motivation｜为什么做：** 硬去重依赖重复阈值，删除相似样本可能同时删掉其中的独特信息；阈值以下的样本又被一视同仁，未利用重复程度的连续差异。（§1、§3，PDF pp. 2–3）
- **Idea / contribution｜怎么做：** 用 KenLM 训练带 Kneser–Ney 平滑的 **4-gram** 模型，以文档 token 条件概率的几何平均衡量 commonness。将文档按 commonness 排序并分位分组，对常见内容给低采样权重，对较少见内容给高权重；温度参数控制权重差异。它是基于语言统计的重采样方法，核心过程不需要语义向量近邻搜索。（§3.2–3.4，PDF pp. 3–4）
- **Experiment｜怎样验证：** 在 RedPajama CommonCrawl、SlimPajama CommonCrawl、Falcon RefinedWeb 上，各训练 1.3B、LLaMA 架构模型至 40B token，评估 Pile/SlimPajama 困惑度及 12 个 few-shot 下游任务。RedPajama 的 20 分组、最大/最小权重约 10 倍配置下，平均下游准确率从 **36.78% 升至 38.55%**（+1.77 个百分点）；在已经严格去重的后两种语料上，达到基线困惑度所需训练步数减少 **26%–39%**。（§4–5.3；Table 1、Figs. 3–5，PDF pp. 4–7）

**总结与原文边界：** 论文证明重新分配训练采样权重可以补充硬去重，主要收益是训练效率与下游质量。作者把更大模型及更多混合数据源上的验证列为后续工作；它不提供重复样本对的检出率结论。（§3–5；Limitations，PDF p. 9）

**阅读范围：** 正文 §1、§3–6、Limitations，Table 1、Figs. 2–7。上述实验数值为作者报告，本次未复跑。
