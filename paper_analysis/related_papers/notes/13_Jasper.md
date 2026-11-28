# [13] GPU-Accelerated ANNS: Quantized for Speed, Built for Change

- **作者与版本：** Hunter McCoy、Zikun Wang、Prashant Pandey；系统名 Jasper。本地为 [arXiv:2601.07048v5，2026-07-31](https://arxiv.org/abs/2601.07048v5)，18 页。首页列出 PVLDB 19(11)，但页码及 DOI 仍是占位符；本笔记按该预印本标识引用。
- **原文：** [本地 PDF](../papers/13_Jasper_GPU_Accelerated_ANNS.pdf)。

**核心：** 在 GPU 上实现可批量更新的 Vamana 图，并通过顺序访问的 RaBitQ 估距和搜索内核优化，兼顾索引更新与检索效率。

- **Motivation｜为什么做：** 动态数据需要持续插入/删除，而部分 GPU 索引更新依赖重建；高维向量消耗显存带宽，图遍历又包含依赖前序结果的随机访问，单靠增加计算并行度难以解决。〔§1，PDF pp.1–2〕
- **Idea / contribution｜怎么做：** 继承 ParlayANN 的批量并行构建思想，将新向量搜索与图修改分阶段执行，再按目标顶点分组并剪枝，避免锁争用。每查询对应一个 CUDA block，以候选项的 visited bit 替代访问哈希表，并使用 16-byte 分块加载。RaBitQ 以量化编码与旋转查询计算内积估距，减少对随机码本查表的依赖；另支持标记删除、连接修复与压缩。〔§3–5，PDF pp.4–8〕
- **Experiment｜如何验证：** 主实验用 A100 80GB，涵盖 BigANN/Deep 各 100M、Gist 1M、OpenAI-ArXiv 2.3M、Text2Image 10M，评估构建、更新及不同 k 的 QPS–recall。表 2 中 BigANN 构建为 327.7 s，对比 CAGRA 的 1323.3 s；Text2Image 为 24.3/619.2 s。§6.3 报告 OpenAI 的 recall@10=0.90 时，RaBitQ 版本比 Jasper 未量化版本快约 1.6×；低维 BigANN/Deep 上未量化版本反而更快。〔表 1–2、§6.2–6.3，PDF pp.9–11〕

**总结与引用范围：** 本文强调更新能力、压缩表示和 GPU 执行的配合。批量插入与查询按阶段交替执行，并不等于两者同时运行；量化优势也依赖维度与召回要求，论文在 Gist/OpenAI 的高召回 100@100 场景报告 CAGRA 重新占优。〔§4.5、§6.3，PDF pp.7、10〕

**阅读范围：** PDF p.1、pp.4–12 的方法与实验，并按需核对 pp.16–18 的量化与加载附录。上述实验数值为作者报告，本次未复跑。
