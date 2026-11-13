# LAION image→image NeMo 固定历史复用评测

用户于2026-11-13要求恢复SIFT复用版结果、四方法汇总，并将同类NeMo复用评测扩展到LAION；LAION SemHash固定M=4。沿用既有获确认的递减簇数、数据与计时口径。

- 固定S=900K；Q为既有独立查询集前100/1000/10000，tau=0.85、0.90；Q内重复保留，Q不插入S。DATA.json指向原FP32归一化输入、独立ID与共同全S精确参考标签。LAION两阈值分别计时，复用同一固定S索引。
- NeMo K=8000/4000/2000/1000/500/250/125/64/32/16/8/4/2/1。每K官方KMeansStage独立对S聚类，cuML L2/seed100/300轮上限；缓存中心、官方标签与按source/id排序的历史CPU原始FP32分区。Q采用与官方相同的PyTorch归一化后cuML predict分簇。
- 每批只处理有Q的簇，调用已审计的官方pairwise_cosine_similarity_batched，B=1024，保留Q来源屏蔽；完整原生块仍计算S-S与Q-Q，Q-Q不触发删除。未换cross-only GEMM。实际簇大小做原分块显存预检，不足则记跳过，不虚构速度。
- 计时从主存Q到完整主存flags，含路由、组织、传输、官方簇内比较、判定与回传；GPU同步。每配置2预热+5正式，中位数/IQR。初始构建/加载/静态布局单列；FP64正确性核验、共同标签与日志压缩排除。
- CPU0–7、GPU0 V100串行；同一GPU的SIFT队列先行，LAION等待前置队列终止再执行。nohup+独立session，stdin关闭，日志和进度持久保存，断开终端不终止队列。不同K独立构建，批次/阈值间复用。
- 质量为查询级删除召回，保存TP/FP/FN/TN及正例比例，精确率门槛99.9%。正式每个配置首轮对完整候选簇做FP64核验；每轮检查达标witness；全部历史官方标签恢复一致性、静态缓存不变检查必须通过。
- 每完成一个K，重审计已完成flags并生成四方法部分结果图；完成全部后生成FINAL_AUDIT。PNG纵轴10的幂，所有标记来自实测，无补点/外推。历史Ours、SemHash skip exact/M4、cached SemDeDup复用原结果并记录来源，不加入旧recluster NeMo。旧历史图保留；本次图的阶段快照保存在plot_snapshots。
- 入口：NEMO_REUSE_RUN=/home/lwx/V100/semantic_dedup_incremental/20261113_laion_nemo_cached_v1 .conda/envs/TCR/bin/python -B -m baseline.dedup_extensions.nemo_reuse_suite queue。进度PROGRESS.json/md，启动LAUNCH.json，结果nemo_k*/RESULTS.json及每轮csv.gz；源码锁LOCK.json，原始向量/索引缓存不提交Git。

当前文档记录协议与启动，不代表正式评测已完成；以实时PROGRESS与FINAL_AUDIT为准。累计成本按单次准备观察值+N×批处理中位估算，未直接测量每个累计工作流。适配同时省去每批Ray与历史parquet组织，不能把全部加速归因于聚类一项。
