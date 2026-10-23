# GPU IVF-RaBitQ 优势验证计划

日期：2026-10-23。用户确认开始落地；首轮具体阶段分析网格已另行确认。

## 1. 定位、目标与证据边界

定位：基于 PyTorch 和自定义 CUDA kernel 实现并优化 GPU IVF-RaBitQ，面向大批量近邻查询和 kNN similarity join。

目标：解释现有性能优势来自哪里，确认显存及完整任务成本的优势，并明确适用范围。当前工作优先解释与验证，不追加新的生产 kernel 优化。

- 复用已完成 batch=1000/10000 曲线；旧 T2I batch=100 仅作历史参考。
- 最新 Ours 结果：`V100/query_optimization/20261011_routing_transfer/`，SIFT 小 batch：`20261011_sift_routing/`。
- 原版到优化版的同索引加速已经验证；CAGRA 曲线为历史测量，不等于同场严格等 Recall 结论。
- 后续整体对照选择达到相同 Recall 门槛的最快实测配置，注明实际 Recall、参数、版本及测量日期。未达到门槛标未达到，不插值造点。
- 内部消融固定索引、query 和候选集合；不能仅凭阶段占比或总 QPS 推断硬件瓶颈。
- 本文规划的实验不自动视为已完成。P2、可选扩展及尚未锁定的消融/显存性能网格另行确认。

## 2. 优先级和交付

| 优先级 | 实验 | 核心问题 | 交付 |
|---|---|---|---|
| P1 | 查询耗时拆解 | batch 增大后，哪一项成本下降？ | 阶段图、工作量与填充率表 |
| P1 | 关键设计消融 | 多 query 共享、融合 top-k、任务准备及矩阵评分的贡献？ | 消融图、正确性及流量证据 |
| P1 | 显存占用 | 同质量是否节省完整索引及运行时空间？ | 常驻/查询/构建峰值表 |
| P2 | 高 Recall 损失分析 | 漏搜还是量化排序误差？ | 覆盖率/Recall/扫描量/耗时图 |
| P2 | 构建及完整任务成本 | 一次性 join 与重复复用各自是否合算？ | 构建表、累计总成本曲线 |
| 可选 | 小 batch、规模/k 扩展、CPU–GPU 协同 | 优势适用边界与扩展潜力？ | 依据前述证据再制定协议 |

## 3. 共同口径

- 三数据集各1M；独立 query、cosine 精确 GT、k=10；首轮缩小到 T2I/SIFT。
- 单张空闲 V100，方法与数据集独立进程串行；记录 GPU UUID、软件、源码 SHA256 和竞争进程。
- 沿用预热2次＋3组×每组3次；报告全部组时间。波动较大反序复核并保留所有组。
- 正式查询包含转换/补齐/旋转、选簇、动态任务准备和工作区分配、评分/局部 top-k、最终 GPU top-k。
- 排除 IO、共同归一化、初始 H2D/D2H、GT、JIT、build；context 等静态准备成本单列。
- 保留历史 manual 的预处理均值＋pipeline 均值，同时单列完整连续调用墙钟。二者不能混写成同一计时。
- CUDA event、CUPTI 和硬件计数器独立采集，不进入正式 QPS；event 包含主机供给间隙，CUPTI kernel 累计时间另列。
- 仅调度/路由/布局变化要求 ID、分数和 Recall 一致；更换计算次序时另报分数误差、同分和质量，不能把质量下降作为加速。

## 4. P1-A 阶段分析

将查询划分为：预处理、选簇、bias/类型准备、静态元数据访问或生成、任务路由、ID 转换、扫描封装、最终合并。报告可合并为五类，但原始八段全部保存。

“扫描”在此表示候选编码读取、近似评分和簇内 top-10 的融合过程；封装还包括输出分配/初始化、tile 准备。不能将其总占比直接解释为显存带宽瓶颈。

记录每批和每 query 时间、每 query 实际扫描量、每簇 query 数、tile 填充率、有效/补齐点积数、算法层逻辑加载字节。逻辑加载不是实测 DRAM 字节；需要硬件计数器才能回答物理流量。

部署对照使用各 batch 接纳配置。隔离 batch 效应时，对同一前10K query 固定 backend/top_c/context，分别执行10×1000与1×10000；不把不同 query 组成或 backend 变化混入 batch 效应。

### 4.1 已确认的首轮网格（2026-10-23）

| 数据集 | batch | top_c | backend | context |
|---|---:|---:|---|---|
| T2I | 1000/10000 | 48 | scan_v6_q32_alias | 否 |
| SIFT | 1000 | 40 | scan_v9_q32_t64 | 是 |
| SIFT | 10000 | 32 | scan_v8_q64_prefetch | 是 |

每项比较 reference 与 histogram **任务路由**，扫描 backend 不变。reference 路由不等于整个 Original 查询后端。

固定10K workload：T2I v6 q32/top_c48/no-context；SIFT v9 q32/top_c40/context。均使用 histogram 路由。分批前后核对候选簇、最终 ID/分数；分批所含前10K完全相同。

不重新扫描历史预算，不重测 CAGRA，不把索引准备写成三次 fresh-build 结果。生产 kernel 保持原样。

## 5. P1-B 关键设计消融

| 次序 | 对照 | 公平性与验证 |
|---|---|---|
| 1 | 多 query 共享 vs 每任务单 query | 仍提供足够 GPU 并行；不用大量空矩阵行人为降低单 query 效率；同步报告占用率/读取量 |
| 2 | 融合局部 top-k vs 写分数后选择 | 相同候选和评分公式；不计算未选簇；中间矩阵过大时用明确分块并计入全部开销，OOM单列 |
| 3 | histogram vs reference 任务准备 | 保持当前扫描 backend/context，不改变预算；首轮直接覆盖 |
| 4 | WMMA vs 合理优化的普通 CUDA 内积 | 尽可能统一输入/累加精度、评分公式；报告误差和 Recall，不能把 FP32/FP16 差异归于 Tensor Core |

各项收益可能相互影响，不能直接相加。共享对照也改变任务形态，不能将全部差值只归因于共享。新增 CUDA 消融先做正确性、内存/同步检查，再明确性能网格。

## 6. P1-C 显存

对象：Ours、CAGRA、cuVS IVF-RaBitQ；三数据集/两 batch，优先 Recall≥.95 代表点，另选历史高预算点。

分别报告：搜索必需常驻索引、查询峰值、构建峰值、进程实际占用。明确活跃 allocation 与 allocator pool reserved、上下文/库开销，不只使用 PyTorch 指标评估 cuVS/RMM。

- 审计 `OursBackend.self.x` 等仍持有的原始数据；分别记录当前程序与释放搜索不需要数据后的部署占用，释放后验证查询一致。
- 所有编码、辅助系数、补齐、IDs、assignments、offset/context、中心、旋转矩阵均计入；共享 storage 不能重复相加。
- 局部候选随 batch×top_c×k 增长；峰值需计入临时工作区及输出。
- baseline压缩/FP16配置若实际可用单列；统一度量和质量，注明版本，不把内存池预留当索引体积。
- 构建峰值必须实测真实构建，加载缓存不能代替；序列化磁盘体积不等于 GPU 常驻空间。

## 7. P2 高 Recall

复用既有 top_c，统计真实 top10 的扫描候选覆盖率及最终 Recall。在相同候选上用原始向量精确评分，隔离分区漏搜和量化排序损失，审计同分 ID。精确评分只作质量诊断，不能混入当前查询曲线。

覆盖率低优先分析选簇；覆盖率高而 Recall低分析量化/数值；候选量快速增长解释高 Recall 成本。仅当分区漏搜明显时，新增普通KMeans与各向异性分区在相同实际扫描量下的覆盖率对照，同时记构建成本。

## 8. P2 完整任务成本

先做独立query对应的跨表 kNN join：一次性构建＋全部查询，与一次准备＋连续多批查询分别报告。构建含聚类、量化、重排、静态元数据；缓存加载成本单列并保留原始构建成本。

GPU内计算与包含传输/结果交付的应用总时间分栏。累计曲线区分实际执行与估算，不把批次吞吐外推当作已完成全量任务。

self-join需单独协议：全库query、按ID排除自身、统一最终输出；CAGRA导航图不能直接当最终top-k结果。

## 9. 可选方向与停止条件

- batch100只补代表点；更大N需真实可用数据及新GT；更大k需先解除当前固定top10特化限制。
- CPU–GPU协同先分析唯一访问簇、每批传输量和复用率，再决定缓存/异步传输原型；不能预设图方法不支持协同。
- 若无空间优势或某消融无收益，照实保留。非饱和DRAM吞吐、SM active高等单个指标不构成瓶颈证明。

## 10. 文件、审计与状态

首轮代码：`baseline/similarity_join_analysis/`。新结果：`V100/similarity_join_analysis/20261023_stage_v1/`。不覆盖历史结果；仅PNG，不输出PDF。

主要实现与参考：`integration_copy.py`、`baseline/query_kernels/`、`baseline/profile_query_accepted.py`、`baseline/benchmark_query_round13.py`。

本任务开始时已有建索引未提交改动，保留并记录源码hash，不隐式纳入提交。每阶段更新本计划和PROJECT_MEMORY，检查diff、仅提交本任务文件并push。

### 10.1 第一阶段已完成（2026-10-23）

- GPU5独立进程串行完成T2I/SIFT：8个部署点（四场景×两路由）及4个固定同10K query调度点。各自索引与P0七张量指纹一致，生产/诊断/原查询的ID和分数一致，固定query分批前后候选簇亦一致。
- 24项合成阶段合同检查通过；原始JSON、GPU监控、CUPTI trace及每query/每簇工作量完整保存。两张PNG、CSV和报告已生成，审计通过。
- 固定同query/backend/top_c/context：T2I10×1000为30.792ms、1×10000为13.613ms（2.262×）；SIFT为11.738/6.194ms（1.895×）。该完整10K调度计时含共同GPU输出缓冲写回，不与历史manual split-sum QPS混用。
- T2I两部署点top_c均48，平均扫描量约23802/23768，tile填充率由.600增至.939，CUPTI扫描每query约2.353us降至1.179us（histogram）。这些观测支持批量执行效率提高，但还不能单独归因于共享。
- reference/histogram任务路由event：T2I小batch .365/.071ms，大batch .559/.160ms；SIFT小batch .252/.031ms，大batch .364/.089ms。相同场景的CUPTI扫描时间接近，任务准备优化的直接效果主要体现在路由阶段。
- 小batch的部分pipeline组即使反序复核后仍有波动（SIFT histogram最大/最小约1.504）；全部组保留，细小QPS差异不作稳定结论，不覆盖历史曲线。固定10K调度组最大/最小均不超过1.008。
- 本轮未采集DRAM硬件字节；逻辑加载量不能当物理流量。未完成单query/非融合/普通CUDA内积消融、三方法显存或完整join成本；这些仍为后续阶段，具体性能网格另行确认。

报告：`V100/similarity_join_analysis/20261023_stage_v1/REPORT.md`；图：`QUERY_STAGE_TIMES.png`、`FIXED_QUERY_BATCH.png`。

### 10.2 第二阶段首项完成：T2I 融合 top-10（2026-10-23）

用户进一步确认先做T2I1M、batch1000/10000、P0索引、top_c48、cosineGT/k10，保持v6 q32 alias与histogram。先落实融合消融，便于保持相同矩阵评分和候选；多query共享仍待后续独立设计，不能用空WMMA行填充的低效单query对照制造优势。

代码：`baseline/similarity_join_analysis/fusion/`；具体协议`PROTOCOL.md`。新增非融合分支以连续线程写出实际候选分数，每个query–cluster任务用一个warp独立选择，稳定处理同分。正式融合对照直接调用当前生产v6；生产kernel/default未改。

| T2I batch | 当前融合完整查询(ms) | 写分数后独立选择(ms) | 融合吞吐倍率 | 非融合有效分数(MiB) |
|---|---:|---:|---:|---:|
| 1000 | 2.964 | 3.363 | 1.135× | 90.80 |
| 10000 | 13.623 | 18.380 | 1.349× | 906.68 |

- 预热2次＋3×3，正反序六组全部保留；组最大/最小≤1.006。这里为同一回放路径的完整连续查询墙钟，不替换历史split-sum QPS。
- P0七张量指纹一致；两方法候选、局部top10、最终ID/分数一致，Recall分别.95390/.95030。24项合成检查及compute-sanitizer memcheck通过（0 errors）。
- 独立CUPTI：非融合评分1.990/10.424ms，独立选择额外.613/5.918ms；当前融合扫描2.315/11.782ms。拆开评分本身较快，但独立选择和中间处理使完整查询更慢。该差异包含实现/寄存器/调度变化，不能全归因于带宽。
- 非融合实际分数90.80/906.68MiB；为避免动态尺寸D2H同步，按索引最大48个簇之和分配安全容量218.81/2188.07MiB。上界准备5.373ms单列；动态分配和前缀每次计时。融合省去候选分数缓冲，两者仍输出共同的局部top10（3.66/36.62MiB）。这不是三方法完整显存比较。
- 结论：本次T2I代表点支持融合top10同时降低完整查询时间和中间空间；不能直接当作对CAGRA的因果解释，也不能外推其他数据集/预算。
- 下一步：多query共享的公平对照；随后完整常驻/查询/构建显存审计。具体新增网格仍须确认，生产优化仅在完整质量和预算回归后接纳。

结果：`V100/similarity_join_analysis/20261023_fusion_v1/REPORT.md`、`FUSION_ABLATION.png`，原始时间、工作量、CUPTI、GPU监控和正确性一并归档。

### 10.3 第三阶段：16/32条query共享对照（2026-10-23）

用户已明确确认T2I1M、batch1000/10000、固定P0索引、top_c48、独立query/cosineGT/k10、单张空闲V100。仍用v6q32/128线程/histogram/no-context/融合top10。代码与协议在`baseline/similarity_join_analysis/sharing/`。

本轮暂不实现单query矩阵填充对照。保持两个16-query WMMA计算组，比较三个模式：当前32条共享一份候选tile（24KiB共享内存）、共享但预留32KiB控制、两组16条独立加载/解码（32KiB）。相同共享容量下的后两个模式用于观察数据复用；前两个用于观察容量的影响。尾组不足16条时不重复加载第二份无效tile，所有模式计算量和融合top10一致。

24组合成局部/最终ID和分数检查通过，覆盖D128/D256、1/17/65 query、空/短/长簇及同分；memcheck 0 errors。正式测量前GPU2、GPU6分别被其他任务占用，独占检查退出，记录保留。当前正式状态以`V100/similarity_join_analysis/20261023_sharing_v1/T2I.json`为准；未生成成功报告前不宣称性能结论。

采用完整连续查询、预热2次＋3×3正反序，计入动态准备/分配及全部计算，排除IO/归一化/传输/GT/JIT/build。阶段/CUPTI另测；保留原始时间、kernel资源和逻辑加载字节，不能将逻辑字节当作实测DRAM流量。当前检验只涉及16→32条共享，不能外推单query/多query全部收益或CAGRA差距。

**报告约定（用户补充）：** 后续每轮采用“实验目的→对照设置→实测结果→原因分析→结论与限制→下一步”，提供足够细节；明确这是验证已有设计还是新增生产优化，避免只报告倍率。任何未完成/受干扰测量均单独说明。

GPU空闲窗口频繁被其他作业使用，新增`sharing/queue.py`等待稳定空闲卡后串行执行并审计。以`20261023_sharing_v1/QUEUE_STATUS.json`和完成后的`RESULT_POINTER.json`为实际状态；每次正式尝试新建目录，保留受干扰记录。成功结果单独提交/推送，其他暂存工作或分支变化会阻止自动Git操作。当前实现/正确性完成不等于正式性能完成。

参考分析角度：[CAGRA](https://arxiv.org/html/2308.15136v1)、[GPU Faiss](https://arxiv.org/abs/1702.08734)、[cuVS IVF-RaBitQ](https://arxiv.org/html/2602.23999v2)、[BANG](https://arxiv.org/abs/2401.11324)、[Fusion-ANNS](https://www.usenix.org/system/files/fast25-tian-bing.pdf)。一般性的IVF压缩/规则访问优势不自动构成独特贡献。
