# [12] CAGRA: Highly Parallel Graph Construction and Approximate Nearest Neighbor Search for GPUs

- **作者与版本：** Hiroyuki Ootomo、Akira Naruse、Corey Nolet、Ray Wang、Tamas Feher、Yong Wang；ICDE 2024。本地为 [arXiv:2308.15136v2，2024-07-09](https://arxiv.org/abs/2308.15136v2)，13 页。
- **原文：** [本地 PDF](../papers/12_CAGRA.pdf)。

**核心：** 从 GPU 并行执行需求出发联合设计导航图与搜索算法，同时改善建图成本、大批量吞吐和单查询性能。

- **Motivation｜为什么做：** 已有图索引通常先为 CPU 设计，再迁移到 GPU；不规则图结构与搜索状态管理影响并行效率，小批量查询尤其难以占满 GPU。〔§I，PDF pp.1–2〕
- **Idea / contribution｜怎么做：** 构建固定出度、无层次的有向图：先用 NN-Descent 建初始 kNN 图，再以邻居排名近似距离进行边重排/剪枝，结合反向边改善可达性。搜索使用 warp 内小线程组协作、top-M 候选维护和可周期清空的访问哈希表；大批量通常一个 CTA 处理一个查询，小批量或大搜索预算时用多个 CTA 协作处理一个查询。〔§III–IV，PDF pp.3–9〕
- **Experiment｜如何验证：** 在 A100 80GB 与 AMD EPYC 7742 上，使用 SIFT、GIST、GloVe、NYTimes 及 DEEP 的百万至一亿规模数据，比较建图时间与 QPS–recall。图 13 的 batch=10K、recall@10 约 0.90–0.95 区间，作者报告相对 HNSW 为 33–77×、相对所测 GPU 方法为 3.8–8.8× 吞吐；图 14 的单查询在 0.95 recall 下相对 HNSW 为 3.4–53×。另通过图重排、warp 分组、哈希表与 CTA 模式的消融验证设计。〔表 I、图 3–16，PDF pp.5–12〕

**总结与引用范围：** CAGRA 说明“适合并行搜索的图”需要与 GPU 内核共同设计。本地版本的实验将数据和图放入显存，初始图在 GPU 构建、优化在 CPU 执行；因此不应将论文实现写成所有建图阶段均在 GPU 上完成，也不应把导航图直接视为最终精确 kNN 图。〔§III-C、§V-E，PDF pp.5、11–12〕

**阅读范围：** 正文 PDF pp.1–12，重点 §III–IV 方法和 §V 实验。上述实验数值为作者报告，本次未复跑。
