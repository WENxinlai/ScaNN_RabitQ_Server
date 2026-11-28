# [09] RaBitQ

**论文：** Jianyang Gao, Cheng Long. *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*. SIGMOD 2024；录用信息见[作者提交的 arXiv 页面](https://arxiv.org/abs/2405.12497)。

**阅读版本：** [本地 PDF](../papers/09_RaBitQ.pdf)，arXiv:2405.12497v1，2024-05-21，22 页。首页的“2018”和占位 DOI 属于模板残留，不作为出版信息。以下页码为 PDF 页序。

**核心一句话：** 用每维 1 bit 的随机量化，以及带误差界的无偏距离估计，在压缩向量上快速筛选需要精确验证的候选。

- **Motivation｜为什么做：** PQ 及其变体的距离估计缺少论文所追求的理论误差界，在部分数据集上误差较大，且精排候选数难以统一设置；作者希望同时获得可分析的估计误差和实用搜索效率。（§1、§2，pp.1–3）
- **Idea / contribution｜怎么做：** 将相对中心的残差归一化，以随机正交变换后的符号编码为 D-bit 串，即 D 维向量每维 1 bit，另存范数和校正量。通过原向量与量化向量的内积校正，构造对随机化无偏的估计器，并证明单位向量内积误差以高概率为 O(1/√D)。提供位运算及 SIMD FastScan 两种评分实现；结合 IVF 后，按误差下界筛掉不可能更近的候选，其余读取原向量精排。（§3–4，pp.3–8）
- **Experiment｜如何验证：** 在 MSong、SIFT、DEEP、Word2Vec、GIST、Image 六个数据集上比较距离相对误差、评分耗时、建索引时间，以及 top-100 搜索的 Recall、QPS 和平均距离比。查询采用 AMD Threadripper PRO 3955WX 单线程、逐条查询；图4中的 IVF-RaBitQ 在所测配置下优于 IVF-OPQ 和 HNSW。GIST 的量化索引阶段使用 CPU 32 线程，RaBitQ/PQ/OPQ 分别为 117/105/291 秒。（§5.1–5.2.3，表3–4、图3–4，pp.9–11）
- **总结与引用范围：** 论文把可分析的量化误差用于候选筛选；误差界是概率保证，IVF 路由仍决定哪些簇会被访问。本文实验保留原向量用于精排，因此“编码主体每维 1 bit”不等于完整搜索系统压缩 32 倍，也不等于无需精排即可保证高召回。（§3.1.3、§3.2、§4）

**阅读范围：** 摘要、§1–5，重点核对 §3–4 方法与 §5.1–5.2.6 实验；未逐步复证附录证明。
