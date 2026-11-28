# [10] Extended RaBitQ

**论文：** Jianyang Gao, Yutong Gou, Yuexuan Xu, Yongyi Yang, Cheng Long, Raymond Chi-Wing Wong. *Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search*. SIGMOD 2025；会议年份由[作者仓库](https://github.com/VectorDB-NTU/Extended-RaBitQ)确认。

**阅读版本：** [本地 PDF](../papers/10_ExRaBitQ.pdf)，[arXiv:2409.09913v1](https://arxiv.org/abs/2409.09913v1)，2024-09-16，16 页。首页“Conference’17 / 2018”和占位 DOI 为模板残留；笔记内容依据该预印本，未混入后续实现。以下页码为 PDF 页序。

**核心一句话：** 将 RaBitQ 从每维 1 bit 扩展到多 bit，以更多编码空间换取更高精度，并通过分阶段读码减少计算。

- **Motivation｜为什么做：** 原版 RaBitQ 的强压缩通常需要读取原向量精排才能获得高召回，削弱了节省内存的目的；简单补零扩维虽能增加编码长度，误差下降却较慢。（§1、§3.1，pp.1–4）
- **Idea / contribution｜怎么做：** 对每维 B-bit 整数网格进行平移、归一化和随机旋转，构造码本；搜索缩放因子的临界值，为每个向量找到量化表示。方法继承无偏估计，并在文中规定的高精度区域证明空间与误差界权衡的渐近最优性。查询时先用各维最高位组成的 1-bit RaBitQ 编码筛选，必要时才读取剩余位细化估计，不访问原始向量精排。（§3–4，pp.4–7）
- **Experiment｜如何验证：** 六个百万级数据集覆盖 MSong、Youtube、两种 OpenAI embedding、Word2Vec 和 GIST；另以 1.135 亿条、1024 维 MSMARCO 验证规模扩展。主实验在 Xeon Gold 6418H CPU 上单线程逐条查询，使用 IVF、top-100，比较相对误差、QPS–Recall 和存储。六数据集主实验中，每维 5/7 bit 分别达到超过 95%/99% Recall，无原向量精排；MSMARCO 的 4-bit 配置达到超过 95%，报告存储 56.94 GB，原向量为 433.47 GB。（§5.1–5.2.4，表1–2、图4–5，pp.7–11）
- **总结与引用范围：** 贡献在于可调精度的压缩表示和按需细化评分；上述召回是所测数据与搜索预算的实验结果，并非任意数据集的保证。B 表示每维位数，完整空间还包括校正量、对齐和索引；文中常数 5.75 的误差公式是经验拟合，应与理论定理区分。（§3.4、§5.1、§5.2.6）

**阅读范围：** 正文 §1–7，重点核对 §3–4 方法及 §5 实验；未逐步复证附录 A–C。
