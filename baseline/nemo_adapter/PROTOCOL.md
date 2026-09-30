# 跨数据集静态阈值去重：三数据集 1M + 10K

2026-09-30；沿用用户已授权的静态跨库范围，不进行增量更新。

## 任务与数据

保留全部 base；query 中仅删除满足 `max_b cosine(q,b) >= tau` 的行。
query-query 和 base-base 相似度不参与决策，行号相同不排除。
已有 embedding 为输入；输出删除 query ID、保留 query ID 及对应归一化 embedding。
SIFT：base/query fvecs（128维）；T2I：base.1M.fbin / query.public.100K.fbin 前10K（200维）；LAION：img_emb_0.npy 前1M / text_emb_0.npy 前10K（512维）。
SIFT 是向量阈值任务；T2I/LAION 是跨模态阈值匹配。这些结果衡量给定 embedding 和阈值规则的一致性，不证明人工语义重复或训练泄漏。

## 两条执行路径

- Ours：现有 `cuda_batched` + fused 8bit 量化；K=2000，seed=100，max_iters=100，现有T/tol保持原值；top_c=2000、返回100候选、query batch=1000。对原始归一化FP32候选重新计算内积并取最大值后判阈值。当前是全簇高质量验证点，不是最快部署预算，不用于宣称最佳速度。
- NeMo cross-dataset adapter：实际调用安装版 `KMeansReadFitWriteStage.setup` 创建的 cuML KMeans，base-only fit，query predict；K=2000、k-means||、seed=100、max_iter=100、tol=1e-4、n_init=1，保留NeMo其余默认值。跨库适配采用每个query所属簇内的base分块FP32 GEMM（query tile=1024，base tile=32768），保存真实base witness。
- 两边均调用 NeMo 原生 `IdentifyDuplicatesStage`（eps=1-tau）和 `TextDuplicatesRemovalStage` 完成阈值删除与最终过滤。所有中间parquet和保留embedding仅放 `.cache/semantic_dedup/`。
- 明确局限：跨库pairwise和单进程调度是本项目适配。没有使用原生单库三角排序规则，也不计Ray分布式调度成本；报告名称使用 **NeMo cross-dataset adapter**，不标作未经修改的官方工作流吞吐。需要原生单库工作流性能时应另列任务。

## GT、阈值与质量

精确GT为相同归一化FP32 base与query的全库余弦top1，TF32关闭，按数组hash缓存。优先核验已有cosine GT，不使用未经验证的原始欧氏GT。
沿用已经运行的阈值：T2I [.50,.60,.70,.80,.90,.95,.98]；SIFT [.85,.90,.95,.98,.99]；LAION保留原计划 [.90,.95,.98,.99]，先报告正样本数，若全部为零，不据此声称100%去重准确。用户已补充确认 LAION [.30,.40,.50,.60] 匹配诊断；其余新扫描仍需确认。
报告TP/FP/FN/TN、precision、recall、F1、与GT的Jaccard/决策一致率；Ours-vs-NeMo另算删除集合Jaccard及对称差。无GT正例时recall/F1记N/A；全空集合Jaccard单独注明vacant，不能作为准确性证据。
验证读取器与既有ANNS归一化数组hash一致；检测分数不得超过精确GT（允许2e-6数值误差）；witness必须是有效base ID且重算分数相符。

## 计时

单张空闲V100，方法顺序执行。完成小数据API/JIT预热后，每方法每数据集独立fresh运行3次。
每次从源embedding文件读取开始：读/归一化 → H2D → 构建 → 搜索/精确验证 → D2H → 写分数 → 阈值识别 → 过滤并写保留embedding。
按阈值分别报告E2E = 共享前缀墙钟 + 该阈值过滤/写出墙钟（每个阈值视为独立使用共享计算的任务）；另保存实际多阈值整段墙钟。
排除import/JIT、GT构建、hash审计及指标计算；缓存聚类不作为fresh build。文件缓存由操作系统管理，非冷盘I/O实验。磁盘写出计至文件关闭，不宣称fsync持久化延迟。

## 对历史初稿的审计

`V100/semantic_dedup_nemo/formal/` 与 smoke 文件保留为早期调试记录，不能用于最终结论：SIFT读取器把float位模式整数转换为float而未view；Ours量化分数直接判阈值；原始GT未统一；无完整过滤写出计时；旧NeMo仅直接调用cuML。旧文件中的status=complete只表示旧程序退出，不是评测验收。
T2I原始top1 ID与新精确余弦GT在10K行一致率100%，无需仅因GT重跑；本轮重跑是为了补齐精确验证、原生阶段及共同E2E输出。

新原始结果、状态、源码hash和报告：`V100/semantic_dedup_nemo/validated_20260930/final_run/`。保存每query分数、witness和删除ID；不覆盖旧结果。

2026-09-30补充授权：用户明确同意LAION增加 [.30,.40,.50,.60] 阈值匹配诊断，保留原高阈值；复用同一份索引/搜索分数，不变更候选预算。
