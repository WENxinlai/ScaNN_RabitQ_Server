# SIFT NeMo 固定历史聚类复用重测

用户于2026-11-12确认新增NeMo同类复用适配并在SIFT重测，沿用已提出的递减K网格。历史SIFT/NeMo结果保留；本运行不改安装包或既有baseline实现。

## 数据与正式配置

- SIFT S=1000000，原始query前100/1000/10000；共享现有归一化FP32输入及完整S精确参考。路径/哈希见DATA.json，正例数36/240/2685。Q内重复保留，S全部保留，Q不插入S。
- tau=.95、查询级删除召回TP/(TP+FN)、删除精确率门槛99.9%；保存TP/FP/FN/TN及无分母N/A。
- K=8000/4000/2000/1000/500/250/125/64/32/16/8/4/2/1，每K独立建立固定S聚类，三个Q批次复用该聚类。
- 保留NeMo原聚类参数：cuML L2 KMeans，max_iter=300、tol=1e-4、seed100、k-means||、n_init1、全S训练；不改为球面KMeans。中心原样保留；SemDeDup仍是球面聚类，两者同K可能有不同分区。
- 官方pairwise_batch_size=1024，FP32输入和计算，TF32关闭。每配置2次预热+5次正式，42配置/294调用上限；首轮同簇FP64正确性检查不计性能。
- 正式GPU为原GPU0 V10032GB UUID GPU-b784bec4-8a6c-c644-f478-271d959a084f，CPU0–7/8线程串行。先等LAION已授权队列结束；小规模验证单独在空闲GPU1、CPU8–15完成，不用于QPS结果。

## 复用适配的具体边界

1. 使用官方KMeansStage和RayActorPoolExecutor，仅输入S，保存官方中心和逐行分簇；聚类阶段未替换成自写kmeans。
2. 建立CPU原FP32历史分区。调用官方RankingStrategy.metadata_based按source/id升序确定历史顺序；Q采用稳定升序局部ID，历史在前、新样本在后，拼接后符合相同排序规则。
3. 以保存的中心恢复cuML KMeans的CumlArray中心与n_features_in_属性，查询仅调用原predict。内部对Q归一化用于路由，原输入FP32副本用于最终簇内比较。构建后逐条验证全部S的恢复路由与官方输出标签一致。
4. 每批只访问Q落入的簇，拼接S_c与Q_c并上传，直接调用官方pairwise_cosine_similarity_batched及此前已验证的history_count屏蔽适配，保留全部原生分块比较，不改为cross-only GEMM，不提前停止。
5. 原生核仍计算S–S和Q–Q矩阵项；Q来源行在判定前屏蔽，Q–Q不能触发删除。S的任何删除结果不应用到历史库。最终只返回Q的flags和诊断信息。
6. 此适配同时省去每批Ray工作流调度、历史parquet往返及重新排序历史的开销。应将整个缓存适配与旧全流程比较，不能把全部速度差归因于“取消聚类”一项。

## 计时、显存及缓存

完整批时间：已归一化主存FP32 Q → Q上传/内部分簇准备 → 固定中心路由 → 访问簇组织与上传 → 官方簇内分块核 → 阈值判定 → 主存完整flags，GPU同步后结束。诊断CPU分数/witness也由当前接口在计时内物化。不同轮次每次重新查询，不复用最终答案。

初始费用单列：数据加载、Ray初始化、S序列化、官方聚类及分区输出、Ray关闭、静态分区和恢复router、索引持久化。全S路由一致性检查和同簇FP64检查属于独立验证，排除查询QPS。OS文件缓存采用warm策略，S分区和Q预驻主存，GPU仅驻中心和所访问的临时簇。

按实际Q路由得到最大合并簇n；估算两块FP32比较矩阵8*n*min(n,1024)字节，加FP32向量、输出数组和2GiB预留，与当时空闲显存比较。与SemDeDup完整矩阵O(n²)预检分开；NeMo分块矩阵空间O(nB)，总比较算量仍O(n²)。极小K若可容纳则执行，耗时如实记录；预检不足不启动比较，不填虚构性能。

原始数据和索引缓存位于忽略目录`.cache/semantic_dedup_incremental/20261112_sift_nemo_cached_v1/`。各K保存中心、完整历史标签、S哈希及缓存哈希，可结合不变S重建相同分区。每次构建完成只清理本次新生成的冗余history/partitioned parquet目录，以限制磁盘增量；历史数据、历史结果和其他任务缓存不动。

## 验证与执行记录

小规模K1/K4、三个独立查询排列已通过同簇FP64判定；同时验证历史重复保留、Q内重复不触发删除、等于阈值、空历史、官方排序和跨批缓存不变。初次恢复cuML中心时发现直接传cupy.ndarray缺少内部ptr属性，已按官方fit的input_to_cuml_array方式恢复为CumlArray；保留初次错误日志，修正后验证通过。

后台队列使用独立session、stdin关闭、日志重定向、互斥锁。进度PROGRESS.md/JSON，启动LAUNCH.json；不受客户端断联影响。已完成K可跳过，未完成K保留并停止等待核查，避免静默覆盖。

最终产物：逐次压缩删除标记、RESULTS.json、官方参数/源码SHA、内存与进程采样、同簇审计、CONFIGURATIONS/NEW_CONFIGURATIONS/TARGETS/CUMULATIVE_COST、QPS_RECALL.png、NEMO_REUSE_COMPARISON.png。主图叠加已有三方法及旧NeMo，纵轴10的幂，实测点不补点/平滑。90/95/99%目标只选满足精确率门槛且所有正式重复达到目标的最快实测配置，未达注明。

内存监测包括构建和独立验证、采样可漏瞬时峰值；累计成本为重复同类批次的算术估计。跨历史轮次比较未进行同轮配对显著性检验。
