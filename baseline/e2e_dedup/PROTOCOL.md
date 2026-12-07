# W3：同模态静态跨集合语义去重（2026-12-07 已确认）

用户已确认本文件的具体网格。本轮仅新增 `baseline/e2e_dedup/` 与 `V100/e2e_dedup/`；不修改根目录生产代码、阶段二脚本、结果和数据。阶段二仍使用 GPU6。

## 输入、输出、GT

固定历史库 S；独立 Q 只与 S 比较。若存在 `cosine(q,s) >= tau`，返回该 query 的重复标记，否则保留。输出主存标记及保留 query ID；不删除历史库、不插入 query、不做 query 之间的去重。已有 embedding，因此不计 embedding 模型生成时间。原始图片文件过滤/复制不属于本次计时。

| 数据集 | base | 维度 | Q | 正式 tau |
|---|---:|---:|---|---|
| LAION image | 990448 | 512 | 100/1000/10000 | .85/.90 |
| SIFT | 1000000 | 128 | 100/1000/10000 | .95 |
| GIST | 1000000 | 960 | 100/1000 | .90/.95 |

复用 `.cache/e2e_final/stage2_local/input/{dataset}/` 的归一化 FP32 base/query 与精确 cosine GT；LAION base=原始图像前990448行、query=末10000行，源ID无交集。输入哈希及原始划分见 preflight/THRESHOLD_DIAGNOSTIC.json。

GT 判定为全库最大 cosine 达到阈值。现有精确 top10 ID 用 FP64 重算 cosine；所有距诊断阈值≤1e-5的6条 query 已再次对全库 FP64 扫描，标签全部一致。这是 embedding 阈值标签，不能当成人工语义重复标注。

GIST保留原数据/GT的10条零向量，cosine=0。NeMo原生归一化不支持零向量，聚类时跳过这些永远不能满足正阈值的行，保存原ID映射；报告有效聚类行数与完整库行数。其他方法不改输入集合。

## 方法与固定参数

- Ours：GPU spherical KMeans，K2000/seed100/20轮/frac1；LAION STPQ head256/R128/local32，GIST160/64/16；SIFT FP16。复用已验证 CUDA v2，tc>1024用既有未融合回退。低预算下 R_eff=min(R,top_c*local_k)，防止请求超过实际候选槽数；不改变已有候选。
- 原系统：阶段二相同 full_scann 分区＋TCR 8bit＋pre-STPQ已接纳查询。沿用现有参数，fresh准备一次。
- 两条自有链路：top_c=1/2/4/8/16/24/32/48/64/96/128/256/512/1024/2000；Top10输出后取原始FP32向量，用FP64 cosine核验、形成标记。原始向量纳入常驻显存，核验、传输纳入查询计时。
- NeMo：复用 `baseline/dedup_extensions/nemo_cached_adapter.py` 的固定S官方流程适配。官方 S-only KMeansStage，seed100/max_iter300/tol1e-4/init k-means||/n_init1；按 source/id 确定性排序，query按官方L2中心路由到一个簇，保留已审计的跨集合Q来源屏蔽及官方全簇pairwise路径（仍执行S–S计算）。K=8000/4000/2000/1000/500/250/125/64/32/16/8/4/2/1；pairwise batch1024。每K单独构建；同一索引用于各Q和阈值，构建成本单列。这是跨集合适配，不声称官方原生增量接口。
- SemHash：官方 from_embeddings/deduplicate＋CPU USearch；M16、efConstruction128；ef_search与k_init各1/2/4/8/16/32/64/100完整交叉。k_init仅通过实例私有函数globals替换首次候选数；保留官方1000候选扩展；按2026-12-07用户更正，跳过记录完全匹配（S:i/Q:i天然不同），保留原生候选余弦复算。记录实际候选请求/返回数，不把k_init称为总访问上限。不修改安装包或共享模块globals。
- 原生 NeMo/SemHash 返回的正例 witness 在计时内再做 FP64 cosine 核验，保证全方法采用同一个 >= tau 边界。该检查只确认实际候选，不引入GT帮助检索。

## 计时与记录

所有方法主时间从主存归一化FP32 query开始，到主存去重标记、保留ID、witness诊断输出完成；包含H2D/D2H、预处理、路由/任务准备、搜索/相似度、最终精确核验和结果整理。排除原始文件读取、共同归一化、GT审计、JIT与一次性索引准备。

每个配置2次预热＋5次正式，正反序各一次，10次正式耗时取中位数，QPS=Q/中位时间，同时报IQR。每次原始秒数/决策指标均保存到 RAW.csv。仅合并两方向均完整的点，不用最快单次。每次审计重复标记和witness；同一索引同参数标记应保持一致。

每份索引fresh构建一次，准备成本单独报告（不声称3次均值），包含必要传输、布局和精确核验原向量准备；一次性任务成本=准备+该配置主查询时间。NeMo内部必要序列化/聚类/整理全部计入准备，临时文件位于本任务专属RAM目录，必须注明此存储介质。不跨数据集复用旧LAION900K结果。

指标：TP/FP/FN/TN、query-level duplicate recall、precision、F1、与GT标记一致率、QPS、中位数/IQR、准备时间、CPU/GPU常驻字节。precision无预测正例时留空；无真实正例时recall留空。常驻GPU包含原向量，内存池预留不算索引字节；SemHash报告USearch memory_usage与原向量，NeMo分列CPU原向量/分区副本及GPU中心。

## 资源隔离与后台执行

固定GPU7 UUID `GPU-e6b436bb-a0cb-728d-ac48-6872928ab120`，每个GPU任务启动前检查≤16MiB占用、利用率0；检测外来GPU进程则终止本任务并标记本段无效。CPU亲和8–15，阶段二0–7；独立进程串行。队列按方法正确性门槛→三数据集自有/SemHash→NeMo逐K跨数据集推进。NeMo低K全pairwise可能耗时很长，逐配置落盘，不承诺与ANN相同完成时间。

`/home`当前仅余6.1GiB，`/dev/shm`约126GiB可用、系统可用RAM约203GiB。NeMo使用 `/dev/shm/lwx_w3_{job}_{pid}` 中自己的临时Parquet，构建完成保存中心/标签到 `.cache/e2e_dedup/`。仅清理自身临时目录，不动下载、历史缓存或阶段二文件；空间不足明确跳过/失败，不缩减数据规模。Ray也使用进程专属RAM目录 `/dev/shm/w3r{pid}`；仅为本进程的启动函数绑定独立ROOT，不修改共享源码文件。

启动：`/home/lwx/.conda/envs/TCR/bin/python -m baseline.e2e_dedup.queue`，由独立session后台启动。状态：`V100/e2e_dedup/QUEUE_STATUS.json`；各job的STATUS/BUILD/RESULT和RAW.csv在runs下。新文本数据以后只扩展registry/协议，当前不自动加入。

## 绘图与溯源

共同函数 `metrics.pareto_frontier`，逐方法/数据集/Q/tau精确应用用户定义的支配关系，保留等坐标并列原始点；先计算完整前沿，再限制显示x=.90–1.00。直连折线，y为log QPS，PNGonly，注明 `Pareto frontier over raw measured points; no smoothing`。不补点、不插值、不平滑；没有点达到显示区间则如实留空。

只读取本次 runs/*/RAW.csv；解析软链接后拒绝任何 V100/polished 路径。SOURCES.json记录原始CSV SHA256，逐query决策CSV.gz与每次flags哈希用于追溯。由于本任务专门要求重复检测横轴，使用 Query-level duplicate recall，而非ANN recall@10。

## 2026-12-07 口径修正与恢复

用户要求恢复历史SemHash skip-record-exact口径，其他参数、M16/efConstruction128、8×8搜索网格、10次计时及精确核验不变。实例私有globals仅将remove_exact_duplicates设为透传；不改安装包、共享模块或图构建。小规模同一图上比较原/跳过路径的flags、witness、scores及候选请求序列。含完全匹配的SIFT完整结果、LAION部分结果与旧图表归档attempts/with_record_exact_20261207，主图重新从runs下原始CSV生成。自有方法已完成结果复用。

NeMo已核实：CachedNeMoRunner构造时仅对S运行一次KMeansStage，保留centers、labels、partitions及已拟合router；query仅predict路由和访问命中簇的pairwise，无fit或pipeline.run。每个K各建一次、成本单列；不同Q/tau/重复计时共享同一runner。簇内仍采用已审计的原生全pairwise路径，包含S–S计算。这与重新执行整套聚类流水线不同。
