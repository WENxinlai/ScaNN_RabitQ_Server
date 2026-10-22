# 固定历史库的增量阈值去重：2026-10-22

状态：用户已确认开始规则验证与独立校准。正式速度扫描须在本阶段报告后锁定每数据集 tau 和 NeMo pairwise_batch_size。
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

NeMo 使用 `.venvs/nemo_curator`，经原 `baseline/nemo_adapter/run.sh` 启动；不安装、不升级。
安装版 nemo-curator1.3.0、torch2.6.0+cu124、RAPIDS25.10，源码哈希为版本依据。
官方 SemanticDeduplicationWorkflow，每批重新聚类 S+Q，PairwiseStage及IdentifyDuplicatesStage不替换。
`source=0/1`，`RankingStrategy.metadata_based(['source','id'], ascending=[True,True])`，metadata_fields=['source']。
Q的原ID映射为 `len(S)+query_row_id`，历史ID为base_row_id，保持唯一且可逆。
eps=1-tau，只提取 Q 标记；S删除结果忽略，不实际删除历史文件。
官方 KMeans 内部再次归一化及 FP32 pairwise 的误差需审计；没有“默认FP16”的先验结论。
单GPU RayActorPoolExecutor用于官方KMeans及pairwise；记录Ray子进程，确认全部工作完成。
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

输出目录拒绝覆盖；失败记录保留，以新的vN恢复。当前尚未提供或授权调用正式扫描入口。
