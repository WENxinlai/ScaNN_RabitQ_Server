# [14] Hitcher: Efficient GPU-based Vector Search via Cluster-Centric Kernel and Hitch-Ride Ordering

- **作者与版本：** Qihui Zhou、Changji Li、Guanxian Jiang、Chenhao Ma、Xiao Yan、Yu Mao、Ming-Chang Yang、James Cheng；KDD 2026，pp.2066–2075。本地为 10 页正式排版，首页 DOI：[10.1145/3770854.3780212](https://doi.org/10.1145/3770854.3780212)。
- **原文：** [本地 PDF](../papers/14_Hitcher.pdf)；[作者 artifact](https://doi.org/10.5281/zenodo.18065757)。以下同时标注 PDF 页与论文页。

**核心：** 面向超过显存容量的在线向量检索，通过同簇多查询共享扫描和尊重到达顺序的任务调度，同时提升吞吐与尾延迟表现。

- **Motivation｜为什么做：** 按 query–cluster 对独立执行会重复加载同一簇；整批重排虽能重叠主机到 GPU 的传输与计算，却让查询等待自身最后一个任务，拉长尾延迟。〔§1，PDF pp.2–3／论文 pp.2067–2068〕
- **Idea / contribution｜怎么做：** IVF 全库放主存、热点簇缓存在 GPU。cluster-centric kernel 将访问同簇的查询分组，由一个 block 共享簇扫描；hitch-ride ordering 优先处理早到查询，并允许后到查询搭乘同簇任务。限制组大小以控制延迟，结合异步传输、部分簇扫描下放 CPU，以及多 GPU 非重叠数据分区。〔§3，PDF pp.4–6／论文 pp.2069–2071〕
- **Experiment｜如何验证：** 在 RTX 4090 24GB、32 核 Xeon、240GB 主存上，用 MSTuring 100M、Wiki 46M、MQA 175M 数据，以 recall@10=0.95 比较 P50/P99 延迟与可承载 QPS；每轮 10K 查询、前 1K 预热，结果取五次平均。表 2 在 P99=100 ms 条件下，相对 Rummy 的吞吐分别为 1.75×、1.60×、9.36×；Faiss 对照为 CPU 版本。图 8 在同一延迟目标下，完整 Hitcher 相对 query-centric 内核变体分别快 1.6×、1.8×、1.5×。〔§4.1–4.3、表 2、图 8，PDF pp.6–8／论文 pp.2071–2073〕

**总结与引用范围：** 核心证据针对超显存、在线到达与尾延迟约束下的 CPU/GPU 协作检索；这些倍数不能直接改写成全库常驻 GPU 的批查询加速。向量量化在本文被列为后续可结合方向，而非主实验已经实现的贡献。〔§3.1、§5，PDF pp.4、9／论文 pp.2069、2074〕

**阅读范围：** 正文 PDF pp.1–9，重点 §3 方法与 §4 实验。上述实验数值为作者报告，本次未复跑。
