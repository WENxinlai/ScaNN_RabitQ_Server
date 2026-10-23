# 固定历史库的增量阈值去重：2026-10-22

状态：规则验证与校准完成，用户已明确回复“采用上述配置”，正式参数已锁定，开始正式速度扫描。
依据：用户 2026-10-22 新版《增量语义去重评测计划.docx》及本次对话的后续确认。
文档 SHA256：75850f4d3317e4426696393ea63eaf84fa6ed6057985eb8af1091c1c1e78d68c。
旧 `baseline/nemo_adapter/` 和所有历史产物保留，不作为本轮官方流程性能结果。

## 用户确认的任务与数据

历史 S 固定、全部保留；现有独立 query 文件作为新增样本来源。每个 q 的参考删除规则为
`exists s in complete S: dot(normalized_FP32(q), normalized_FP32(s)) >= tau`。
只输出本批 Q 删除标记，不把保留 Q 插入 S。找到任意达标对象即可，不评估 ANN Recall@10。

用户明确选择现有 base/query，不从 base 划出 query；因此 LAION/T2I 是跨模态向量阈值匹配，SIFT 是向量系统测试。
这些标签不等于人工语义重复或下游模型质量。

| 数据 | 历史库 | 独立 query 文件 | 校准条数 | 正式实际 batch |
|---|---|---|---:|---|
| LAION | img_emb_0.npy 前1M，512维 | text_emb_0.npy 共1,000,448条 | 10000 | 100/1000/10000 |
| T2I | base.1M.fbin，200维 | query.public.100K.fbin 共100000条 | 10000 | 100/1000/10000 |
| SIFT | sift_base.fbin，128维 | sift_query.fbin 共10000条 | 2000 | 100/1000 |

LAION 源文件为 FP16，统一转 FP32 再归一化，不能恢复源文件精度。其余读取 FP32。
样本键为 (数据集, base/query 文件身份, 原行号)，不得因 base/query 行号相同排除匹配。
固定 NumPy PCG64(seed=100) 的 query ID 排列，前校准条数为校准集，剩余为测试候选池；各分区内部按原行号升序。
保留 ID、文件及规范化数组 SHA256。只取足够测试候选得到去重后10000条，不跑整个百万 query 文件。
SIFT 独立校准后无法组成真实10K测试批，禁止重复样本填充。

零向量或非有限输入先报错，统一排除策略另行记录，不能悄悄缩小历史库或改变 Q。
共同批内去重按原 query ID 升序，精确比较当前行与已保留行，有 >=tau 匹配则剔除，否则保留。
阈值附近 FP64 复核，最终保留行之间严格低于 tau；记录被剔除行及保留 witness。
测试 Q100/Q1000 是去重后 Q10000 的嵌套前缀，因此跨 batch 同时改变了查询子集，不能单独归因为 batch 效应。
校准只访问校准向量和完整 S；原文件哈希允许顺序读取全部字节，但不使用测试标签或测试质量选参数。

## 参考标签及精度

FP32 分块穷举完整 S：query_tile=128，base_tile=65536，TF32/AMP关闭。
最大分数距任一候选 tau <=1e-4 的 query 对完整 S 重新做 FP64 穷举，不能仅复算原第一名。
另固定32个校准 query 做完整 S FP64抽查。FP64裁决基于同一份规范化 FP32 数组，不另换原始输入。
精确同分时记录最小 base 原行号；最大分数、witness、边界复核标记、标签均保留。

校准候选：LAION [.30,.35,.40,.45,.50]；T2I [.50,.55,.60,.65,.70]；SIFT [.90,.95,.98]。
这些只用于独立校准，正式每数据集固定一个 tau。0.95不是跨模态语义真值，不因测试召回不足改 tau。
统计 TP/FP/FN/TN、正例比例、重复召回率 TP/(TP+FN)、删除精确率 TP/(TP+FP)；无分母记 null/N/A。
主比较精确率门槛0.999；不达标和 N/A 结果单列保留。

## 两个流程

NeMo 使用 `.venvs/nemo_curator`，经原 `baseline/nemo_adapter/run.sh` 启动；不重复安装或直接升级。
2026-10-22用户另行明确批准仅补齐18个缺失Dask/UCX依赖；已有包版本和官方semantic源码哈希全部不变，CUDA继续复用TCR。
安装版 nemo-curator1.3.0、torch2.6.0+cu124、RAPIDS25.10，源码哈希为版本依据。
官方 SemanticDeduplicationWorkflow，每批重新聚类 S+Q，PairwiseStage及IdentifyDuplicatesStage不替换。
`source=0/1`，`RankingStrategy.metadata_based(['source','id'], ascending=[True,True])`，metadata_fields=['source']。
Q的原ID映射为 `len(S)+query_row_id`，历史ID为base_row_id，保持唯一且可逆。
eps=1-tau，只提取 Q 标记；S删除结果忽略，不实际删除历史文件。
官方 KMeans 内部再次归一化及 FP32 pairwise 的误差需审计；没有“默认FP16”的先验结论。
单GPU RayActorPoolExecutor用于官方KMeans及pairwise；使用官方RayClient维持1 GPU/8 CPU的专用head，记录Ray子进程，确认全部工作完成。
官方executor每阶段ray.shutdown会断开client，但不会停止由RayClient启动的独立head；head启动为一次性环境初始化，各阶段actor创建/销毁仍计入每批。
固定 init=k-means||、n_init=1、max_iter=300、tol=1e-4、seed=100、fit_data_fraction=None。
正式 n_clusters=[500,1000,2000,4000,8000]，pairwise_batch_size校准候选=[512,1024,2048,4096]。

Ours 使用 TCR，S一次性建索引后复用：K=2000、seed=100、max_iters=100、T=.1，8bit/floor/128量化候选。
沿用查询优化P0使用的 cuda_cached+fused；batch_size=16384、cluster_tile=2000、solve_batch=128、refresh_interval=20。
非默认路径，部分构建依赖是本任务前已有未提交文件；记录全部源码SHA，不隐式提交这些文件。
LAION scan_v7_q32_prefetch（100/1000有context，10000无）；T2I scan_v6_q32_alias（无context）；
SIFT100/1000 scan_v9_q32_t64（有context）；均显式 histogram routing。
batch100首次迁移必须与reference核对ID、分数、删除标记，不能引用1000的性能作为证明。
top_c=[1,2,4,8,16,32,64]、target_k=10。先屏蔽非法ID，再以规范化FP32原向量复算并判阈值。
原向量常驻GPU、另保留主存输入；分别报告内存、初始上传、Q传输/复算/回传费用。

## 计时与交付

主计时连续包围：主存已准备FP32 Q -> 主存完整删除标记。
NeMo包括Q输入组织、必要读写、每批重新聚类、排序、官方簇内比较、阈值识别、结果读取。
Ours包括Q传输、旋转、选簇、任务准备、扫描、汇总、原向量复算、判定、结果回传。
共同排除embedding生成、批内去重、GT；一次性初始化/JIT预先完成，但每批必要actor创建/调度不能排除。
历史数据持久化、索引初建、加载、context准备单列；初始准备+实际多次处理累计成本同时报告。
QPS分子只取实际Q，不取NeMo内部处理的S+Q。

同一空闲V100严格串行，首轮选择GPU0；运行时采样UUID、显存、利用率和全部计算进程。
自然暖文件缓存、不清系统缓存；相同文件系统，写到关闭不声称fsync持久化。
每配置2次预热+至少5次完整重算，中位数/Q1/Q3及全部原始值，不复用最终答案。
计算精度选择发生在校准阶段；正式只比较冻结配置。工作区分配计入对应请求，不免费缓存query状态。

正式图横轴重复召回率，纵轴完整每批秒数或QPS，legend Ours/NeMo Curator；PNG only。
90%/95%/99%目标下选满足精确率门槛的最快实测配置，报告实际质量和NeMo/Ours耗时比；未达到则注明，不外推。
新产物 `V100/semantic_dedup_incremental/<run>/`；向量、索引和庞大官方中间parquet位于忽略的 `.cache/semantic_dedup_incremental/<run>/`。
提交本任务协议/代码、原始小型结果、删除标记、标签、审计、PNG及成本表；不上传原始数据、pt缓存或第三方源码树。

## 当前执行入口

`bash baseline/incremental_dedup/run.sh 0 prepare -m baseline.incremental_dedup.test_rules --gpu --output <run>/RULES.json`

`bash baseline/incremental_dedup/run.sh 0 nemo -m baseline.incremental_dedup.nemo_native --output <run>/native_smoke_vN`

`bash baseline/incremental_dedup/run.sh 0 ours -m baseline.incremental_dedup.ours --output <run>/ours_smoke_vN`

`bash baseline/incremental_dedup/run.sh 0 prepare -m baseline.incremental_dedup.calibrate --dataset LAION --output <run>/LAION`

`bash baseline/incremental_dedup/run.sh 0 nemo -m baseline.incremental_dedup.tune_native --calibration <run>/LAION --tau .35 --output <run>/native_LAION_vN`

官方运行参数校准：在完整1M S与独立校准Q上用K2000跑一次完整workflow（不是正式计时样本）。
LAION暂用tau=.35、Q100，T2I暂用.55/Q1000，SIFT暂用.95/Q1000，仅为校准输入，不冻结正式tau。
从其官方聚类结果按簇大小等分位点选最多16簇（包含最小/最大），官方PairwiseCosineSimilarityStage.process扫描512/1024/2048/4096。
每档2次预热+5次重新计算，计读/排序/FP32比较/写出，校验分数和ID；这是阶段参数校准，排除Ray/聚类，不得画作完整每批速度。
报告选取的簇、实际大小及计时全样本，候选最优batch仅供正式协议确认；正式主时间仍完整请求计时。

输出目录拒绝覆盖；失败记录保留，以新的vN恢复。

## 2026-10-22 正式锁定与执行

用户确认：LAION tau=.35 / pairwise_batch_size=1024；T2I .55 / 4096；SIFT .95 / 1024。
精确率门槛.999；top_c、n_clusters、2次预热+5次测量沿用上文，正式记录在
`V100/semantic_dedup_incremental/20261022_formal_v1/LOCK.json`。
校准续报在 `V100/semantic_dedup_incremental/20261022_calibration_v1/NATIVE_REPORT.md`。
完整校准workflow K2000统一计算batch1024，不能将随后推荐计算batch误认为该次workflow的输入。

正式数据已独立准备：LAION遍历全部990448条测试候选，精确贪心去重后1739条，100/1000就绪、10000明确不足；
T2I检查43669条后取得10000条，三档就绪；SIFT检查1018条取得1000条，两档就绪。
所有拒绝witness均FP64复算，所有保留样本对均FP64确认<tau，完整S参考及32行FP64抽查通过。
不把不足的1739条冒充batch10000，也不对其追加新的正式batch规格。

正式入口：`bash baseline/incremental_dedup/run.sh 0 prepare -m baseline.incremental_dedup.queue_formal --gpu 0 --run V100/semantic_dedup_incremental/20261022_formal_v1 --calibration V100/semantic_dedup_incremental/20261022_calibration_v1 --phase measure`。
严格串行，LAION Ours→NeMo，随后T2I、SIFT。所有预热及实测删除标记、质量、原始时间和Q的官方分数均保存。
官方每次新建唯一工作目录，不复用上轮结果；审计及小型原始结果写完后，清理**该次新生成**的可再生中间parquet以控制磁盘占用。
历史产物、原始数据、校准中间文件不清理。文件缓存采用自然暖缓存，不清系统缓存。
Ours索引一次新建，额外做一次索引序列化/重载哈希校验并单列费用，重载后重建context。
初始构建/主存加载/上传/静态context与重载分别记录；逐配置另跑事件诊断分解Q上传、查询、FP32复算/判定、标记回传，诊断不进入主时间样本。
所有正式batch和top_c均与reference核对ID、量化分数及删除标记，包含batch100。
若重复测量质量有差异，保存各次计数及范围，曲线用召回中位数和范围；90/95/99%目标选取要求五次均满足召回及精确率门槛的配置，不挑选最好的一次。

## 用户授权的空闲卡并行验证

用户随后明确允许Ours换一张空闲卡并行验证。GPU1（同型号V100-SXM2-32GB）执行T2I/SIFT完整Ours网格，
数据、阈值和参考标签不变，索引与输出独立保存在`20261022_ours_parallel_v1`；不重复生成测试集或参考标签。
GPU0上正在进行的NeMo不被中断，原主实验保留GPU0双方同卡计时。GPU1结果用于提前确认Ours正确性与质量/速度，
不与GPU0 NeMo直接合成同卡加速比。主实验PROVENANCE记录并行验证时间范围；两卡仍共享主机CPU和文件系统。

## 中断后的原协议恢复

2026-10-23发现前一日队列和监控进程已不存在；旧running状态不代表仍在运行。
恢复保持原GPU0、LOCK、数据、核心算法与计时边界。完整配置及其标记保留；
不完整配置的RESULTS快照、标记和GPU日志归档后，完整重跑该配置的2预热+5次测量。
恢复使用新的Ray会话、历史输入文件和逐次临时目录，不覆盖中断时留下的中间产物。
恢复初始化费用在RESULTS.resumptions中单列，原初始成本表保留；最终报告披露跨重启测量。
独立监督进程刷新进度并在全部配置完成后调用原最终审计、报告和同步流程。

后台启动入口为 `bash baseline/incremental_dedup/start_formal_background.sh`，默认上述正式目录。
入口使用 `nohup setsid`，标准输入接 `/dev/null`、输出写入忽略缓存中的独立日志，保存PID。
若监督器持有运行锁，则直接报告已有任务，避免重复运行；新启动前检查同一GPU0空闲。
2026-10-23已运行的恢复任务使用等效的Python `start_new_session=True`和标准流重定向，
检查确认PPID=1、SID=PID、无控制终端，不为更换启动命令而中断当前测量。
这能应对普通SSH断联；不能保证抵御重启、OOM、SIGKILL或系统按用户/作业组清理进程。
