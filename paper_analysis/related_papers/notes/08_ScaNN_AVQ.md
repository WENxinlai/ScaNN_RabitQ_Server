# [08] ScaNN / Anisotropic Vector Quantization

**论文：** Ruiqi Guo, Philip Sun, Erik Lindgren, Quan Geng, David Simcha, Felix Chern, Sanjiv Kumar. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization*. ICML 2020, PMLR 119:3887–3896。[正式论文页](https://proceedings.mlr.press/v119/guo20h.html)

**阅读版本：** [本地 PDF](../papers/08_ScaNN_Anisotropic_Vector_Quantization.pdf)，10 页会议正文版本；以下页码为 PDF 页序。

**核心一句话：** 为最大内积检索设计量化损失，让压缩更重视可能进入检索结果的高分向量，而非平均对待所有重构误差。

- **Motivation｜为什么做：** 传统量化最小化向量重构误差，但检索真正关心的是高内积候选的排序与分数；对所有 query–data 对同等优化，可能把精度花在无关候选上。（§1、§3，pp.1、3）
- **Idea / contribution｜怎么做：** 用真实内积的权重函数加权分数近似误差。在查询均匀分布于单位球面的假设下，损失分解成残差相对于原向量方向的平行项与正交项；对论文规定的偏重高分的权重函数，平行项受到更大惩罚。论文进一步给出交替进行分配、码本更新的 AVQ 算法，并扩展到 product quantization。（§3–4，pp.3–6）
- **Experiment｜如何验证：** 在单位归一化的 GloVe1.2M（120 万条、100 维）上，固定其他条件比较损失，报告 Recall1@10 和真实 top-1 内积的相对估计误差；图3显示各向异性损失改善二者。固定每向量 100/200 bit，与 QUIPS、LSQ 比较 Recall1@N，图4a中均占优。完整 ScaNN 结合量化、SIMD 评分与树索引，在 Intel Xeon W-2135 单 CPU 线程下比较 11 个 baseline 的 QPS–Recall10@10，图4b显示高召回区间优势。（§5，pp.6–8）
- **总结与引用范围：** 核心贡献是与高分检索目标一致的量化损失；完整系统性能由多个组件共同实现。正文中的理论对象是加权分数误差，不能直接改写为粗分区路由召回保证。Recall1@N 指真实第一近邻是否进入前 N 项，与 Recall10@10 不同。（§2.2、§3、§5.2–5.3）

**阅读范围：** 正文 §1–6；本地文件不包含文中引用的附录 §7，因此此处不引述附录实验数值。
