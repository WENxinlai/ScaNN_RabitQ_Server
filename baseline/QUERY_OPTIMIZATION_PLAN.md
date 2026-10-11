# GPU 查询优化计划：保持召回质量，缩小与 CAGRA 的吞吐差距

日期：2026-10-08。状态：**首轮P0耗时分析已确认并完成，尚未实施查询优化。实测结论和更新优先级见第7节。**

## 1. 结论与适用范围

有明确的工程优化空间，值得推进；目前不能保证在三个数据集、所有 Recall 区间超过 CAGRA。优先顺序为：**消除重复预处理 → 改善搜索并发及负载分配 → 优化局部选择与全局合并**。先保持索引、候选簇与量化评分不变，逐项验证收益。

当前五方法图采用 **1M base + 独立 query 前1000/10000条的 cosine ANNS**。它可支持跨表 kNN join 的查询性能研究，但没有直接测量全量 self-join 的输出和端到端成本。此次沿用该已建立的研究口径。

对数纵轴压缩了视觉距离，应按相同质量门槛的实际 QPS 比较。下表来自当前 publication 图的原始文件，规则为“在所有 Recall≥0.95 的有效实测点中，选择最快点”，**无插值，实际 Recall 仍有差异**。

| 数据集 | batch | Ours QPS | Ours 实际 Recall | CAGRA QPS | CAGRA 实际 Recall | CAGRA/Ours |
|---|---:|---:|---:|---:|---:|---:|
| SIFT | 1000 | 251.6k | .95770 | 895.0k | .96360 | 3.56× |
| SIFT | 10000 | 548.3k | .95076 | 1217.1k | .95702 | 2.22× |
| T2I | 1000 | 140.7k | .95390 | 217.6k | .95060 | 1.55× |
| T2I | 10000 | 270.2k | .95030 | 134.8k | .95803 | 0.50× |
| LAION | 1000 | 31.6k | .95210 | 92.9k | .95220 | 2.94× |
| LAION | 10000 | 37.7k | .95010 | 107.5k | .95012 | 2.85× |

T2I 大 batch 已有竞争力；LAION 需要接近3倍的整条查询加速，SIFT 小 batch 的目标更难。T2I 两方法在 .95 附近的采样疏密不同，0.50×是当前已测预算的门槛比较，不能称为精确相同 Recall 下的2倍优势。

当前 Ours 六条历史曲线均未提供 Recall≥.99 的点，不能声称已在 .99 区间胜过 CAGRA，也不能把最后一个点外推到 .99。固定候选集合的工程优化通常不提高召回上限；高召回能力需要另外诊断覆盖与量化排序误差。

### 证据和可复现性

- 图：`V100/anns_five_method_summary/QPS_RECALL_5METHODS_PUBLICATION.png`。
- 绘图来源：`draw/draw_five_method_publication.py`、`V100/anns_five_method_summary/PUBLICATION_SOURCES.json`。
- Ours：`V100/index_build_optimization/20260922/{SIFT,T2I,LAION}.json` 中 `methods.cuda_cached_fused.measurements`。这是建索引加速后的数据，查询仍用原 kernel。
- CAGRA：SIFT/T2I 的 `V100/anns_confirmed/{dataset}/cagra_repeat.json`；LAION 的 `V100/anns_confirmed/LAION/run_20260914_recovery/cagra.json`。
- 本轮只读重算脚本：`python3 baseline/analyze_query_gap.py`。输出 `V100/query_optimization_analysis/20261008/HISTORICAL_GAPS.json`，包含 .85/.90/.95/.98/.99 五个门槛、实际 Recall、参数、原始计时组与文件哈希；缺失门槛记录 null。
- 已核对以上六个输入与 publication manifest 的 SHA256 一致，两方法 base/query 哈希一致；当前 `integration_copy.py` 哈希与三个 Ours 日志一致：`7a18ab71f9bdea6c2d7b745bc9a29ae5501f319c7e5bd4282e668b0a22a9408e`。
- 两方法来自不同日期的历史实验，上表用于设定优化目标。最终“超过 CAGRA”的判断需同卡、同场重测。

## 2. 本地 CAGRA 源码存在，可以直接参考

本地路径：`/home/lwx/cuvs_rabitq/`，Git HEAD `52793fc83b61d52e44922b45d0e7a764ca24c657`。该副本存在已有修改，包括 `detail/cagra/utils.hpp`；此次未修改它。历史 CAGRA 实际运行于 `cuvs_env` 中 **cuVS 26.02.000**，不能未经构建来源核验就把本地 HEAD 当成当时二进制的精确源码版本。

| 本地参考位置 | 已核对的机制 | 对我们的启发 |
|---|---|---|
| `cpp/src/neighbors/detail/cagra/search_plan.cuh:110` | AUTO 按候选池大小、query数量选择 single/multi CTA | 调度应适应工作量，避免固定一种线程块组织 |
| `cpp/src/neighbors/detail/cagra/search_single_cta.cuh:103` | 根据候选数、共享内存、batch调整block；候选较多时采用radix选择 | 联合优化共享内存、线程数和选择算法 |
| `cpp/src/neighbors/detail/cagra/search_single_cta_kernel-inl.cuh:104` | warp bitonic sort/merge，寄存器与共享内存分层协作 | 候选选择和合并可多线程协作，避免每个query串行插入全部候选 |
| `cpp/src/neighbors/detail/cagra/compute_distance_standard.hpp:48` | 距离计算描述符按team与维度匹配 | 为维度/工作负载提供少量专用kernel |
| `cpp/src/neighbors/detail/cagra/search_plan.cuh:26` | workspace资源、stream感知分配及相同size下避免重分配 | 明确索引/工作区生命周期，避免重复准备 |

上述机制是源码事实；其在本项目中的收益尚未测量。CAGRA 通过图遍历选择候选，我们会扫描选中簇内的向量，二者实际距离计算次数可能不同。不能仅复制 CAGRA 的线程数或 top-k 就预期获得相同 QPS；不把其图遍历直接替换成我们的默认检索算法。

## 3. 当前查询流程和具体优化机会

`integration_copy.py` 的主要路径：

query 转半精度/补齐/旋转 → 与2000中心计算得分并选 top_c → 按簇整理 query任务 → 量化向量扫描、每簇top-10 → 所有候选簇合并出最终top-10。

### 3.1 每个 batch 重算索引静态信息：优先消除

`optimized_search:337` 每次执行：

- 对1M `primary_assignments` 做 `bincount`，生成 counts 与 offsets；固定索引下这些值不变。
- `original_indices_reordered.int()` 对1M重排ID重新转型；当前 `OursBackend.build` 保存的是 int64 排序结果。
- 多次分配任务张量与输出缓冲区；大共享内存设置也发生于 launch 路径。

**改法：** 增加 `QueryIndexContext`，构建或加载时缓存 counts、int32 offsets、int32 original IDs、维度与kernel配置；每个执行上下文维护可复用workspace。静态准备成本计入 build/load，峰值内存单独报告。每次请求需要的清零、任务重建仍计查询时间。索引更新后显式失效缓存，禁止用重复query输入缓存答案。

原候选、分数和浮点运算不变，这项适合首先验证。静态开销对小 batch 影响可能更大；具体占比需要profile。

### 3.2 全局排序与任务打包

`optimized_search:345–365` 展开 batch×top_c 个 query–cluster 对，使用通用 `torch.sort` 分组；构造两个 int64 arange/repeat 张量，再 gather、转 int32，最后 `unique_consecutive` 得到动态数量的任务。

**改法：** 先保留排序路径作为reference，再实现针对2000簇的 GPU histogram → prefix sum → scatter。由原 flat slot 推导 query ID、cluster rank，避免重复长张量；固定长度簇描述表允许跳过空任务。热点簇原子竞争必须测量，必要时分块局部计数后归并。`unique_consecutive` 是否引起host等待由trace确认。

簇内query顺序可以变化，但必须保留原query/rank对应的唯一输出槽。不能少扫描候选簇、丢失任务或重复写入。排序替换不预设一定更快，作为独立开关消融。

### 3.3 LAION 的共享内存和并发限制：重点kernel方向

`kernel_fused_topk:81` 一个block负责一个活跃簇；簇内所有query按64条一组顺序循环，向量按16条一组循环。每个block固定128线程。

`launch_fused:274` 的共享内存需求为 `(16D+64D)×2 + 64×16×4 = 160D+4096` 字节：

| 补齐维度D | 共享内存/block | 仅按96KiB共享内存计算的block/SM上限 |
|---:|---:|---:|
| 128 | 24KiB | 4 |
| 256 | 44KiB | 2 |
| 512 | 84KiB | 1 |

LAION D=512 时最多一个这样的block驻留一个SM，即4个warp；Volta上限为64个warp/SM，共享内存约束下理论上限为6.25%。实际占用率还受寄存器、尾部工作量等因素影响。**这证明存在资源约束，不证明它已是最大耗时来源，也不意味着占用率提高几倍就加速几倍。** 硬件依据：[NVIDIA Volta Tuning Guide](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html#occupancy)。

**两条分开实施、再组合的改法：**

1. 把task拆成“簇 × query tile”，热门簇的多个query tile交由不同block执行，降低长尾；一个query在同一簇仍扫描全部向量。先不拆向量维，避免引入额外归并。任务表准备成本计入查询。此改法改善负载分配，但单独使用不会降低84KiB/block。
2. 对D分块搬入shared，尝试64/128维tile，保持原有每16维的WMMA累加顺序；或测试16/32 query小tile。降低共享内存占用，保留现有64query/full-D版本用于对照。分块会增加同步、重载和可能的bank冲突，须同时看HBM流量、Tensor Core利用率、等待与端到端时间。优先优化LAION，不能强行让SIFT使用同一tile。

只用V100支持的WMMA与同步机制；不依赖Ampere及更新GPU的异步拷贝指令或TF32/FP8路径。

### 3.4 局部 top-k 与最终 merge

`kernel_fused_topk:125–148` 每批16个向量之后，由最多64个线程分别对一个query做串行插入排序，另64个线程在该阶段没有选择工作；每个候选可能移动长度10的数组。`search_with_precomputed_inputs:575` 再对每条query的 top_c×10 个结果调用通用 `torch.topk` 和 gather。

**改法：**

- 局部选择测试warp协作的top-10/bitonic merge，先与小K串行插入比较，不预设复杂选择必然有利；关注寄存器spill和同步开销。
- 各簇已产生有序top-10，可做分层的精确top-10合并；避免再次处理无关的全部候选排序信息，融合最终ID输出。分层归并应保持同一评分下的最终top-10，明确同分处理。
- 全部输出槽有写入保证后才考虑去掉 `torch.full` 初始化；空簇、簇小于10以及尾tile仍需正确填哨兵。
- batch10000/top_c512时，仅中间score+ID已是约409.6MB，尚不含任务缓冲；降低读写是值得测量的方向，不能靠不输出必要候选获得虚假加速。

### 3.5 小算子融合与后续可选项

- 合并类型转换、bias、任务准备中的简单操作；coarse GEMM和rotation当前由库执行，先测占比，不从重写GEMM起步。
- 当前CUDA launch未显式传入PyTorch current stream（`launch_fused:279`）；引入workspace或图捕获前加入device guard、正确current stream和生命周期管理，并测试非默认stream。现有默认stream结果不能因此直接判为错误。
- CUDA Graph只在动态输出形状与workspace问题解决后评估。图捕获/准备成本另报，输入更新计时；若CPU发射耗时很小则停止此方向。
- `full_pipeline_search` 中 return 后的旧代码不可达，清理可提高可维护性，不能当作运行时加速。
- 当前Recall@10走融合top-k分支。`max_hits.item()`和全量dense候选输出属于较大K的另一分支，不把它们误判为这次ANNS的瓶颈。

## 4. 分阶段实施和决策条件

| 阶段 | 工作与预计文件 | 完成条件 |
|---|---|---|
| P0 | 新增 `baseline/profile_query_pipeline.py`，保留未插桩reference；分解请求延迟、kernel、任务大小和资源 | 得到每数据集/两个batch的真实耗时占比，确定P1/P2/P3先后 |
| P1 | 新增 `baseline/query_kernels/` 与context接口；`integration_copy.py` 增加可选backend；调整OursBackend准备静态元数据 | 固定索引、相同候选下正确，记录新增准备成本；查询出现可重复收益 |
| P2 | 拆query任务与D分块CUDA kernel，分别消融再组合；保留旧kernel | LAION整条查询改善；SIFT/T2I回归通过，必要时按维度分派 |
| P3 | GPU任务分组、局部选择、最终merge按profile优先级落地 | 各开关有独立时间/质量对比；不只报告最快局部kernel |
| P4 | 三数据集完整QPS–Recall、同场CAGRA复测，更新图表/报告/记忆 | 报告胜出/持平/落后区间与未覆盖区间，不概括成全域胜出 |

每阶段独立commit；仅纳入本任务文件。当前目录有其他建索引优化的未提交修改，实施前记录其快照和依赖，不能顺手提交或覆盖。新查询context在原reference或已有cached+fused构建上均可使用；查询加速阶段固定同一份索引以隔离变量。

**投入决策：** 若profile显示某环节仅占总时间10%，完全消除也最多带来1.11倍整体加速。LAION想达到2.9倍，至少要消除约66%的原请求时间；如果仅靠可优化部分达不到，不承诺超过CAGRA。再分析每query扫描向量数、簇内真邻居覆盖率和量化排序误差，决定是否另立算法改进任务。

## 5. 评测协议（P0范围已确认完成；优化实现网格尚未执行）

### 5.1 数据、质量与工作负载

- SIFT/T2I/LAION各1M base，原独立query前1000/10000；同一输入文件和现有cosine精确GT，k=10。先LAION，再SIFT/T2I回归。
- 固定已有cached+fused索引参数：K=2000、T=.1、seed100、最多100轮、tol=1e-5、8-bit、128量化候选。同数据集reference/新query backend使用相同索引张量，不让重建差异混入查询回归。
- 搜索预算严格重放各数据集 `20260922` 日志中的全部 `top_c`，不额外减少预算或扩大候选集合。P0选择达到Recall≥.90/.95/.98的最快旧版点作分解诊断；无满足点就明确缺失。
- 小规模正确性用真实数据切片及确定性构造的空簇、簇大小<10、非整tile、同分、偏斜任务；仅验证实现，不用于性能结论。

### 5.2 时间边界和执行参数

- 单张空闲V100，同卡交替旧/新实现；记录GPU UUID、时钟、温度、显存、并发进程。预热2次、3组×3次同步墙钟计时，保留每组原始时间；出现回退或异常噪声后才追加交替复测。
- 为历史可比，主QPS沿用 `benchmark_qps_recall_cuda_manual`：**单独测量query cast/pad/rotation均值，再加上coarse+bias+任务整理+kernel+最终top-k均值**。它是两段相加的请求成本。另测直接调用 `full_pipeline_search_from_raw_queries` 的连续端到端墙钟作为交叉验证，不能悄悄用不同计时方式替换主曲线。
- 初始H2D、读取、归一化、GT、JIT、结果D2H不计入查询。所有query相关变换、工作区reset、GPU最终top-k计入；仅静态索引元数据可移入build/load。
- 完整build单独三次fresh build，计入新增metadata/context和必要workspace准备；如果按batch/top_c延迟扩容，单列首次请求准备时间和常驻内存，不隐藏它。查询数据、搜索答案不能在计时外预处理或缓存。
- P0插桩运行与性能运行分开：NVTX/torch profiler或Nsight观察GPU时间、host等待、kernel数、shared/register/occupancy、访存；不把profiling运行的QPS写入正式图。无profiling权限时先用CUDA events与编译器资源统计，不伪造硬件counter。
- 新执行配置草案：query tile=16/32/64；D tile=64/128/full-D；线程数先保留128，按profile再测试64/256的合法实现；任务分组sort/histogram；selection旧插入/warp协作；merge原torch/分层。逐项筛选，避免全参数笛卡尔积；GT只用于质量验证，不按单条query的GT决定搜索预算。
- CAGRA先复测历史 .90/.95/.98门槛所选参数；正式对比重放历史完整网格，保持历史build配置。若不重测，图例/报告必须明确CAGRA为历史数据。调整CAGRA预算另行确认。

### 5.3 正确性与验收

1. 结构性优化：同一输入、索引、top_c，核对任务集合、扫描向量集合、分数、局部/最终top-10；无越界ID、无重复ID。相同评分的边界同分单列，不能只凭Recall接近判断正确。
2. 更改浮点顺序的kernel：记录误差分布、top-10集合差异和GT Recall差异；首轮保持FP16输入/FP32 WMMA累加、原scale/norm/bias格式。偏差逐层定位；不静默切换更低精度。
3. 性能：同时报告固定top_c与相同Recall门槛的QPS。提议稳定回退超过3%时必须复核并修复/回退该分派；3%仅是复测触发线，不能把它当作已获准的性能损失。最终目标为可重复无回退，Recall不降低；若同分/舍入导致变化，展示具体幅度再由用户确认。
4. 超过CAGRA：以同场、相同质量门槛且实际Recall接近的重复实测为证据；两者实际Recall分离过大时仅称门槛比较，不插值冒充实测。记录全部点，保持PNG和历史图不变。

产物建议：`V100/query_optimization/<run_date>/` 下保存协议、源码/输入/索引指纹、trace、每组计时、正确性、显存、消融表和PNG。当前 `V100/query_optimization_analysis/20261008/` 仅是历史分析，不混入正式新测试。

## 6. 暂不纳入等价工程优化的方向

减少top_c、改变量化bit数/候选数、改变分区中心、query低精度量化、启发式提前终止、引入graph路由，会改变候选或评分，应另立实验。精确rerank可能改善量化排序误差，但无法找回未访问簇内的邻居，而且有访存/计算成本；若后续研究，需保持独立标记、计入全过程并先确认新口径。

以上为源码分析阶段的方案；首轮实测后，以第7节的优先级为准。


## 7. P0耗时分析完成：实测后调整优先级（2026-10-08）

用户已确认首轮耗时分析。结果位于 `V100/query_optimization/20261008/REPORT.md`，图为 `QUERY_STAGE_TIMES.png`，表为 `STAGE_TIMES.csv`。三数据集1M、两个batch、历史.90/.95/.98门槛各一点，共18点；每个数据集固定一个cached+fused索引。分阶段版和原查询的ID、分数18/18逐位相同。当前生产查询代码未改动。

| 数据集 | 扫描阶段占比 | 静态准备占比 | 任务整理占比 | 最终merge占比 |
|---|---:|---:|---:|---:|
| LAION | 95.3–98.9% | 0.05–1.16% | 0.47–1.82% | 0.29–0.72% |
| SIFT | 73.2–94.4% | 0.65–7.33% | 1.72–11.94% | 1.39–2.44% |
| T2I | 85.4–96.7% | 0.28–4.00% | 1.06–6.63% | 0.81–1.52% |

占比为9次CUDA event区间均值，包括CPU发射造成的stream空隙；CUPTI纯kernel时间另外保存。扫描包含输出分配/初始化、WMMA和局部top-k；局部选择尚未独立计时。没有取得访存/计算硬件counter，不声称已确定为带宽或算力瓶颈。

**更新顺序（对应前述四项）：2 → 1 → 3 → 4。**

1. 主线优先改扫描kernel：先独立实现簇×query tile调度，再实现D分块降低shared，最后组合。LAION trace核实128线程、80寄存器/线程、84KiB shared。B1000/top_c77 query tile有效槽位约47.8%；B10000/top_c180单簇最多8994条query，原block顺序处理141个tile。先改善并发和偏斜任务，不减少扫描候选。
2. 静态counts/offsets/ID缓存保留为低风险小提交，主要改善SIFT小batch。LAION这一项占比很低，不再把它作为填平约3倍差距的主力。
3. 任务整理优先减少张量复制/构造，按收益决定是否替换sort为histogram/scan/scatter。SIFT小batch这项约8%–12%，价值高于LAION。
4. 最终merge普遍不足2.5%，暂缓全面重写。簇内top-k在扫描kernel内，需在主线中进一步诊断/消融，不能用最终merge很小推断簇内选择不重要。

按LAION扫描阶段占比估算，即使其余开销完全消除，也仅约1.01–1.05倍整体加速；想跨越历史CAGRA差距，必须显著加快扫描kernel或另行研究减少有效计算量的算法方案。

原manual、连续端到端及分阶段无events调用分别计时。SIFT/T2I出现慢计时组，已追加7点无插桩复核；新准备索引的七个张量SHA256与首轮完全一致。首轮与复测全部保留。GPU采样未发现GPU0其他计算进程；采样间隙不作无干扰承诺。当前只完成瓶颈分析，没有查询加速结果，也没有新CAGRA成绩。

分析脚本 `baseline/profile_query_pipeline.py`、`baseline/recheck_query_profile.py`，运行入口 `baseline/run_query_profile.sh`；绘图 `draw/draw_query_profile.py`。完整trace压缩后归档；LAION初版路径记录错误只修复元数据，实际runner快照与错误记录保留。

## 8. 第一轮扫描优化完成与下一步（2026-10-09）

### 8.1 原版保留和范围

原版kernel保留在`integration_copy.py`中，默认后端`reference`，Git原文件基线为`b8c33ac`。新增代码位于`baseline/query_kernels/`，只有显式设置`RABITQ_QUERY_BACKEND`才启用优化。用户本轮只确认LAION 1M；没有扩大到SIFT/T2I，也没有重测CAGRA。固定同一索引、独立query、cosine GT、k10、两个batch、全部历史top_c，预热2次＋3×3计时。所有新增GPU任务准备都计入查询。

### 8.2 已落地与实测结论

1. **拆query任务**：原先一个block依次完成一个簇的多个64query tile，现在每个tile独立调度；GPU生成描述表，避免读取任务数造成CPU同步。
2. **维度分块**：一次装入128维，shared从84KiB降到24KiB，保持原16维WMMA累加顺序；代价是重复加载query和更多同步。
3. 两项各自和组合均已消融。D128单独多数点变慢；B1000组合最好，B10000只拆任务最好。按batch固定选择后端，未按GT或每个搜索预算择优拼线。

| LAION batch | 固定后端 | 完整预算数 | QPS倍率范围 | 倍率中位数 | Recall≥.95原版→新版 | 历史CAGRA |
|---|---|---:|---:|---:|---:|---:|
| 1000 | scan_split_d128 | 44 | 1.352–1.568× | 1.399× | 31.6k→43.3k | 92.9k |
| 10000 | scan_split | 44 | 1.140–1.292× | 1.252× | 37.6k→48.0k | 107.5k |

同一预算的返回ID、分数和Recall全部一致，完整扫描无回退点；72项边界/同分/非默认stream测试通过，memcheck 0 errors。原始24条消融、176条组合版配对、88条仅拆分版配对全部保留。七个索引张量哈希跨运行完全相同。新增静态缓存为零，准备索引的一次耗时不作为三次fresh build成绩。

**结论：LAION查询已加速且质量不变，尚未超过历史CAGRA。** .95门槛处差距约2.15×/2.24×；双方实际Recall不完全一致、CAGRA为历史计时，仍需同场复测才能形成严格新胜负结论。此次工程优化不改变原约.987的Recall上限。

### 8.3 两张交付图与证据

- 原版/新版两线图：`V100/query_optimization/20261008_scan/QPS_RECALL_BEFORE_AFTER.png`；原版同卡配对实测，纵轴k单位。
- 五方法更新图：`V100/anns_five_method_summary/QPS_RECALL_5METHODS_QUERY_OPTIMIZED.png`；只替换LAION Ours，SIFT/T2I和其他baseline保留历史结果，并在图顶注明。
- 详细报告、门槛CSV、完整原始计时、源码/输入/索引哈希、GPU监测、验证清单及memcheck日志：`V100/query_optimization/20261008_scan/`。旧图不覆盖，未补造数据点。
- 原CUDA评测源码压缩存档为`EVALUATED_OPS.cu.gz`；当前源码只清理行尾空白，token一致性与哈希映射见`SOURCE_PROVENANCE.json`。build准备依赖工作区已有未提交实现，本次仅提交查询任务文件，不隐式纳入其他工作。

### 8.4 下一阶段优先级（建议，尚未执行）

| 优先级 | 方向 | 依据和落地方式 | 验证要求 |
|---|---|---|---|
| 1 | 扫描内部诊断＋query tile/布局 | 当前tile64在低密度任务有空槽；测试16/32的合法WMMA布局，保持128线程起步，观察query重载、shared与并发的权衡。先区分装载、WMMA、局部top-10成本，避免只按资源数字选配置。 | 同索引同候选，分数和ID一致；完整请求计时。新tile网格需确认。 |
| 2 | 簇内top-10并行选择 | 当前每query串行插入16个候选，可能限制加速；若内部profile确认占比高，尝试warp协作或小块归并，显式保持候选次序和同分规则。 | 检查所有同分/边界，不能只比较Recall；统计寄存器/同步成本。 |
| 3 | 静态元数据缓存及任务准备 | LAION静态准备仅约0.05%–1.16%，单靠此项难以填平CAGRA差距；SIFT小batch占比更高，可在其回归批准后推进。 | 准备时间计入build/load，query相关工作仍计入查询。 |

最终merge占比低，暂不整体重写。FP16/FP32评分精度、top_c、量化位数和分区均保持；减少候选或新增精确rerank属于单独的算法实验。下一轮不能保证超过CAGRA，应以实测收益决定是否继续投入。

## 9. 第二轮：小query tile与SIFT回归（2026-10-09，评测网格已确认）

用户已要求继续按第8.4节顺序推进，并将SIFT加入性能回归。用户已确认具体执行网格，并明确LAION/SIFT必须分别测试、避免同一卡并发造成OOM。执行器采用独立进程严格串行：正确性→memcheck→LAION→SIFT，前一进程完全退出释放显存后启动下一个。

### 9.1 第一阶段实现设计

- 保留生产reference和第一轮tile64实现；新实现将query tile作为编译期参数，候选tile仍16，线程128，FP16输入/FP32 WMMA及升序16维累加不变。
- 同步修改shared布局、query装载界限、输出槽、GPU任务前缀及多发射上限，避免仅修改kernel循环却沿用tile64描述表的错配。
- query tile16/32/64分别有1/2/4个warp参与WMMA。128线程均参与装载和block同步；共享内存节省不代表实际吞吐必然提高。

| query tile | LAION full-D shared | LAION D128 shared | SIFT full-D shared |
|---|---:|---:|---:|
| 16 | 33KiB | 9KiB | 9KiB |
| 32 | 50KiB | 14KiB | 14KiB |
| 64 | 84KiB | 24KiB | 24KiB |

以上按`(16+query_tile)*D_tile*2 + query_tile*16*4`计算，仅是资源需求。SIFT D=128，两种D配置合并，避免重复测试相同数学工作。减少query tile会增加任务数及向量重复装载，这些开销均计入查询。

### 9.2 已确认性能协议

- LAION/SIFT各1M，选同一张空闲V100顺序测量，每数据集固定相同索引；延续历史K2000/T=.1/seed100/100轮上限/tol1e-5和8-bit量化。构建只作准备，不伪装为新的三次构建成绩。
- 原独立query前1000/10000、cosine精确GT、k10；先历史Recall≥.90/.95/.98对应top_c，比较reference、上轮tile64及新tile16/32（128线程，full-D或D128）。每个batch固定胜出配置再重放全部历史top_c；不增搜索预算，不混合各预算的最快实现。
- 预热2次＋3×3平均；主QPS仍为预处理计时＋完整pipeline计时，包含任务表、扫描和最终GPU top-k，排除读取、初始传输、GT、JIT、索引构建。所有原始组保留；明显噪声或回退交替复测并合并组。
- 逐点核对最终ID、分数、Recall及无效/重复ID，合成测试补齐tile16/32边界、同分、空簇、非默认stream；原实现保留。
- 扫描内部装载/WMMA/局部选择诊断独立运行，不把插桩耗时当正式QPS；若使用block内计时，说明barrier等待和插桩扰动，不能将其直接解释为原kernel精确成本比例。
- 后续静态元数据缓存在同一诊断预算下消融，准备耗时及常驻内存单列，索引更新显式重建context；候选与query相关计算不能缓存。局部top-k新算法须先依据诊断结果提出具体变体，再确定验证范围。
- 新结果建议位于`V100/query_optimization/20261009_tiles/`。输出原版/新版对照及五方法更新PNG；T2I和其他baseline保留历史数据，原图不覆盖。

### 9.3 执行条件

本次只读资源检查时8张V100均被其他任务使用、采样利用率100%。正式性能计时等待空闲卡，不停止他人任务，也不将竞争条件下结果用于性能结论。当前没有第二轮GPU测试结果。

### 9.4 实现状态与执行入口

- 独立`tiles_v2.cu`/`tiles.py`支持query tile16/32/64以及full-D/D128，原`ops.cu`保留。新扩展已完成V100 sm70编译检查；GPU2忙卡上340项正确性与memcheck通过（0 errors），正式性能等待空闲卡。
- 新`QueryIndexContext`显式缓存counts、offsets和int32原ID；缓存绑定原张量及版本，替换或PyTorch原地修改会拒绝旧context，跨stream通过ready event保证可见。外部CUDA写入须显式重建context。
- 诊断版使用block内clock计时记录装载、WMMA、评分/局部top-10、输出及各自等待；profile模板与正式kernel分离。诊断比例包含插桩扰动，不能代替硬件counter，也不能直接声称原kernel精确耗时占比。
- 正式入口`bash baseline/run_query_round2.sh --output-dir V100/query_optimization/20261009_tiles`：连续三次采样为空闲才选卡，逐步骤独立进程；百万评测每组测量前后检查其他GPU进程，干扰或错误即停止并保留原始结果。
- 默认生产查询仍为reference、query_context=None。新增配置未完成GPU验证前不视为可替换生产默认的版本。

### 9.5 忙卡上完成验证，正式计时继续等待

GPU2显存充足，可安全容纳合成小测试，已完成340项输出/边界/同分/stream/context验证；memcheck重复全部340项、0错误。这些执行没有产生正式QPS。证据以源码哈希绑定，可供正式队列复用。

6号卡曾出现短暂空闲，随后又被其他作业占用。正式队列要求连续三次空闲采样，并在百万测试各组前后检查其他进程；没有停止或改变其他用户任务。程序已实现、默认原版保留，第二轮最终吞吐结论仍待LAION/SIFT完整测量。


## 10. 第二轮完成与下一步优先级（2026-10-10）

第9节等待状态已结束。空闲GPU2先完成LAION，再完成SIFT，之后串行补测SIFT小batch；队列、监测和源文件/索引哈希已经审计通过。两个数据集各1M，固定索引，历史搜索预算、独立query、cosine GT与预热2次＋3×3计时均保持。

### 10.1 最终结果

| 数据集 | batch | 最终配置 | 预算数 | 相对原版QPS倍率范围 | 中位倍率 |
|---|---:|---|---:|---:|---:|
| LAION | 1000 | tile32/D128＋静态context | 44 | 1.344–2.113× | 1.534× |
| LAION | 10000 | tile64/full-D，无context | 44 | 1.140–1.292× | 1.251× |
| SIFT | 1000 | tile64/full-D＋静态context | 25 | 1.081–1.268× | 1.203× |
| SIFT | 10000 | tile64/full-D＋静态context | 25 | 1.177–1.360× | 1.332× |

倍率对应同卡、相同预算配对，含图中Recall范围之外的预算。全部返回ID、分数和Recall与原版一致，原版为默认、优化后端显式启用。340项正确性与memcheck 0 errors已通过；独立审计同时检查原始QPS算术、完整预算、GPU串行和来源哈希。

SIFT小batch诊断选出的tile16在完整网格的三个高预算点回退2%–9%，因此保留失败候选记录，再完整复测tile64＋context的25个预算。最终采用整条补测曲线，没有逐点挑选不同实现。LAION小batch比首轮优化的QPS中位再提高约10%，但最高预算单点低约0.7%；大batch仍选首轮实现。这说明更小的query tile并非普遍更快。

| 数据集 | batch | 原版QPS（Recall≥.95） | 最终QPS | 历史CAGRA QPS | CAGRA/最终 |
|---|---:|---:|---:|---:|---:|
| LAION | 1000 | 31.6k | 47.0k | 92.9k | 1.98× |
| LAION | 10000 | 37.7k | 48.1k | 107.5k | 2.23× |
| SIFT | 1000 | 244.8k | 290.6k | 895.0k | 3.08× |
| SIFT | 10000 | 543.1k | 735.3k | 1217.1k | 1.66× |

每列是达到门槛的最快实测点，实际Recall不同，详见`RECALL_TARGETS.csv`；其他baseline没有同场重测。查询已加速、质量保持，尚未超过历史CAGRA。不能将对数图上的视觉接近当作速度接近。约.985–.987的原Recall上限保持，未增加搜索预算。

静态context占3.838MiB，准备约0.54–0.61ms（补测0.536ms），属于额外build/load成本。query相关任务表、扫描和最终top-k仍在计时内。本轮没有重测三次建索引耗时。

### 10.2 下一步建议（尚未实现或开展新性能网格）

1. **局部top-10减少串行比较。** SIFT大batch插桩中评分/局部top10及等待占67%–68%，LAION约25%–30%。当前代码已经使用`final_score > top_scores[K-1]`跳过无希望候选；下一步应围绕16候选串行评分和插入while循环，比较固定长度展开、并行评分后有序插入，以及小块稳定选择/归并，避免重复实现已有门槛判断。任何变化都保留同分排序规则、哨兵和原分数精度，先做边界/同分验证，再比较完整请求时间。小batch需要补充最终tile64内部诊断，不能使用被淘汰tile16的占比作为定量依据。
2. **LAION装载与同步。** 小batch插桩装载/等待占46%–50%，大batch装载/等待35%–36%、WMMA/等待38%–40%。检查query重载、量化向量解码、shared访存与同步次数，优先验证向量化装载及复用，谨慎评估双缓冲增加的shared和寄存器成本。V100不使用Ampere专有异步拷贝指令。
3. **保留按batch选择配置及显式缓存。** LAION B10000缩小tile降低复用，SIFT B1000 tile16高预算发生回退；继续把完整预算回归作为准入条件，不凭三个诊断点就替换默认。静态缓存已落地，其收益主要在SIFT；最终merge依然低优先级。

插桩占比为block-cycle加总，含等待且有测量扰动，不能解释为原kernel精确墙钟拆分或保证收益。局部选择、装载的新变体需要明确实现开关、合法配置与验证网格后，再按项目要求确认正式性能范围。此次不扩展T2I，也不新测其他baseline。

### 10.3 产物

目录`V100/query_optimization/20261009_tiles/`保存完整结果：`LAION.json`、`SIFT.json`、`SIFT_B1000_FALLBACK.json`、日志/监测、`VALIDATION.json`、`REPORT.md`、`SUMMARY.json`、`RECALL_TARGETS.csv`和`PLOT_SOURCES.json`。

- `QPS_RECALL_BEFORE_AFTER.png`：LAION/SIFT两个batch各一panel，仅Original/Ours两条曲线，纵轴k单位。
- `QPS_RECALL_5METHODS.png`：五方法汇总，只替换LAION/SIFT Ours，其余为历史结果；旧图不覆盖，无PDF。
- 重现图表：`TCR/bin/python draw/draw_query_round2.py --results /home/lwx/V100/query_optimization/20261009_tiles`（TCR为`/home/lwx/.conda/envs/TCR`）。数据审计：`python3 baseline/validate_query_round2.py --results /home/lwx/V100/query_optimization/20261009_tiles`。
- 原始实现与第一轮CUDA仍保留；测量源文件哈希包含工作区原有构建优化依赖，本次不隐式提交其他任务改动。


## 11. 第三轮落地：固定展开top-10与向量化装载（2026-10-10）

用户已明确批准LAION/SIFT同卡串行验证。范围与完整计时边界见`V100/query_optimization/20261010_selection/PROTOCOL.md`。本轮固定第二轮各batch的tile/D分块和context开关，仅比较top-10展开、装载打包及两者组合；先三个诊断预算，胜出配置再完整回归，未扩大搜索预算。

### 实现及算法约束

- `baseline/query_kernels/selection_v3.cu`独立保留原候选顺序、评分表达式、WMMA升序16维累加、浮点精度与top-10哨兵。旧`ops.cu`和`tiles_v2.cu`不改，默认reference不改。
- **固定展开插入**：原先动态`pos`和while改为编译期固定10项从后向前移动；只有严格大于才插入，旧候选同分时优先。避免交换携带候选的写法打乱已有同分项顺序。增设交错同分测试核对完整ID和分数。
- **向量化装载**：对项目中对齐分配的tensor，每次读4个uint8量化码并转换为两个half2，每次读2个half query；原整数0–255转换值与half比特保持。dim是16倍数，验证32/128/144/256/512，覆盖D128非整块尾部；只针对CUDA对齐分配的输入使用这些变体。
- 两项开关独立，后端为`scan_v3_q{32,64}[_d128]_{insert,load,both}`；对齐边界、候选/查询尾块、空簇、全同分/交错同分、stream与context共905项检查通过，memcheck 0 errors。
- 编译资源检查`CUDA_RESOURCES.txt`显示：未展开的正式kernel栈帧80字节，展开后0；D128未打包寄存器93→80，full-D为80→72。组合D128用96寄存器，体现装载打包与寄存器压力权衡。这里是编译器资源记录，不能直接当作实际访存计数或全部加速来源。

GPU6已以独立进程串行完成LAION→SIFT正式评测，两组均正常退出，未监测到同卡其他计算进程。全部预算相对同场第二轮配置无回退，所有候选原始点保留。原版/最终两线图与五方法汇总已输出在第三轮目录，旧图保留。


### 11.1 正式结果与接纳配置

| 数据集 | batch | 相对第二轮QPS中位提升 | 相对最初原版中位倍率 | 完整预算数 |
|---|---:|---:|---:|---:|
| LAION | 1000 | 57.9% | 2.436× | 44 |
| LAION | 10000 | 20.5% | 1.509× | 44 |
| SIFT | 1000 | 42.1% | 1.718× | 25 |
| SIFT | 10000 | 47.2% | 1.952× | 25 |

四组均选择两项优化的组合：LAION1000=`scan_v3_q32_d128_both`＋context；LAION10000=`scan_v3_q64_both`、无context；SIFT两batch=`scan_v3_q64_both`＋context。每batch固定一个后端，未按预算拼接。全部最终ID、分数、Recall与reference逐位一致；默认reference继续保留，显式选择新后端。

相对第二轮完整预算倍率范围：LAION小/大batch为1.489–1.648×、1.182–1.209×，SIFT为1.243–1.471×、1.368–1.507×。中位数/范围包含低于图中.85起点的历史预算。LAION触发1组、SIFT触发15组计时波动或候选回退复核，原始组与反序复测组完整保留并合并，没有只保留最快组。

| 数据集 | batch | 新版QPS（Recall≥.95） | 历史CAGRA QPS | CAGRA/新版 |
|---|---:|---:|---:|---:|
| LAION | 1000 | 74.5k | 92.9k | 1.25× |
| LAION | 10000 | 57.9k | 107.5k | 1.86× |
| SIFT | 1000 | 394.8k | 895.0k | 2.27× |
| SIFT | 10000 | 1093.7k | 1217.1k | 1.11× |

这些是达到门槛的最快实测点，实际Recall未完全对齐，baseline没有同场重测。差距已缩小，尚不能宣布整体超过CAGRA。LAION小batch在.98门槛取点为28.4k vs 28.0k，但实际Recall分别.9812/.9850，不能据此宣布严格同Recall胜出。原Recall上限未提高。

新增context本轮准备LAION1.130ms/SIFT0.656ms，3.838MiB，仍归build/load。没有新增三次构建评测。审计`VALIDATION.json`覆盖905项正确性、memcheck 0 errors、来源/索引哈希、QPS算术、预算完整性、GPU进程和严格串行执行。

### 11.2 后续方向和界限

固定展开已消除动态插入的栈帧，后续不重复将其作为待做项。新插桩结果：LAION小batch装载/等待约52%–54%、评分/top10约16%–17%；大batchWMMA/等待约47%–48%、评分/top10约14%。SIFT大batch评分/top10约33%–36%（上轮约67%–68%）。这些是含等待的block周期比例，不能当作无插桩kernel绝对耗时。

下一轮优先检查LAION查询块重复装载与D128同步成本，再考察候选块复用/布局；SIFT剩余评分/top10仍值得验证协作评分后稳定归并。WMMA与装载占比上升，继续只优化插入的边际收益会减小。新候选tile、线程布局或精度设置尚未实现、未获性能网格确认，不能预先声称收益。

完整原始结果、消融、两张PNG、来源清单与门槛CSV见`V100/query_optimization/20261010_selection/`。已测实现提交`5eae988`；构建准备依赖已有工作区build优化，源码哈希留存，未隐式提交其他任务文件。


## 12. 第四轮：查询共享复用与协作评分（2026-10-10）

用户已确认 LAION/SIFT 串行验证，具体网格见 `V100/query_optimization/20261010_reuse/PROTOCOL.md`。继承第三轮各 batch 的 tile/D/context；先三档诊断预算独立/组合消融，再固定胜出配置重放全部历史预算。候选若在完整预算回退，整条曲线保留第三轮。原版及前三轮实现保留。

- `reuse_v4.cu`：D128 路径预载整块 query 并跨候选复用，最后一轮 MMA 后用已有结果存储 barrier 保护后续写入；LAION1000 shared 增至 38KiB，需要验证占用率代价。
- 协作评分使用 128 线程分摊每 query 的 16 个分数计算；后续按原候选顺序执行第三轮固定展开 top-10，严格保留同分优先级。附加 barrier 和 shared 写回可能抵消并行收益。
- 独立开关已实现，605项正确性、memcheck 0错误、98项racecheck/synccheck子集通过（0竞争/同步错误）；GPU6上LAION→SIFT串行正式队列已完成，结果见下节。计划保持 ID/分数/Recall 一致，完整计时内包括任务准备和 GPU top-k，不扩大候选或搜索预算。


### 12.1 正式结果：四组继续保留第三轮

已完成 LAION/SIFT 各1M、batch1000/10000。LAION 24条消融＋176条全预算配对记录，SIFT 18条消融＋100条全预算配对记录；分别覆盖每batch 44/25个历史 top_c。LAION触发7组、SIFT15组反序复核，原始/复测组均保留并合并。所有候选消融和最终全预算ID/分数/Recall一致，0无效/重复ID。七个索引张量哈希与P0一致；GPU6监测未发现同卡其他任务，两个数据集进程严格串行。

下表为三个诊断预算上，新候选相对同场第三轮QPS比值的几何平均变化：

| 数据集 | batch | 查询复用＋尾同步精简 | 协作评分 | 组合 | 最终选择 |
|---|---:|---:|---:|---:|---|
| LAION | 1000 | −15.6% | −3.5% | −15.6% | 第三轮 q32/D128/context |
| LAION | 10000 | 已有复用，跳过 | −3.5% | 跳过重复 | 第三轮 q64/full-D |
| SIFT | 1000 | 已有复用，跳过 | −4.2% | 跳过重复 | 第三轮 q64/full-D/context |
| SIFT | 10000 | 已有复用，跳过 | −9.1% | 跳过重复 | 第三轮 q64/full-D/context |

**本轮新增实现未获得可接纳的加速；正式采用的查询配置保持第三轮。** 最终图表使用第三轮配置本轮的全预算复测，未将第四轮更慢的候选替换上去，也未按预算拼接不同实现。对第三轮的1.0倍率是保留同一配置/记录，不能解释成新候选同速。

相对最初原版的本轮配对全预算QPS中位倍率：LAION小/大batch为 **2.473×/1.507×**，SIFT为 **1.709×/1.974×**；这些属于前三轮累计收益。Recall≥.95最快实测点：LAION **74.8k/57.9k**，SIFT **374.7k/1080.6k**。历史CAGRA相应 **92.9k/107.5k、895.0k/1217.1k**，仍没有整体超过CAGRA；实际Recall不同，详见门槛CSV，不能宣称严格等Recall同场对照。

context准备LAION0.636ms/SIFT0.715ms，占3.838MiB，归额外build/load成本，无新三次建索引结论。605项正确性、memcheck零错误、98项racecheck零竞争及synccheck零错误均通过；`VALIDATION.json`核验完整预算、源码/索引/图表来源、QPS算术、进程串行与GPU监测。默认reference不改。

### 12.2 原因分析与下一步（尚未落地的新假设）

- 查询复用使LAION q32/D128 shared从14KiB增加到38KiB/block，可能降低并发。协作评分增加shared写回、一次barrier及重复的元数据访问。本轮实测只证明当前实现回退；具体开销归因尚无硬件counter验证。
- 优先研究 **warp内评分与有序选择**：让产生16个query点积结果的warp继续处理同一组query的评分/top-10，尝试用warp同步替代结果读取前的block同步。保留候选顺序、严格大于、相同WMMA累加和最终ID布局；候选矩阵复用的跨warp屏障仍需保留。新增映射需重新通过尾块/同分/stream与racecheck。
- 其次研究 **D256维度分块**：对LAION大batch在full-D的84KiB共享占用与D128更多分块/同步之间取折中；q64/D256约44KiB，收益待测，不预先保证。
- 暂不推进更大的常驻query缓存或全block评分并行，不改变精度和搜索预算。上述新实现及参数网格尚未确认，本轮到此归档。

### 12.3 交付

结果目录 `V100/query_optimization/20261010_reuse/`，报告 `REPORT.md`，两图 `QPS_RECALL_BEFORE_AFTER.png`、`QPS_RECALL_5METHODS.png`；仅PNG，横轴recall@10、纵轴QPS，其他baseline/T2I使用历史数据，旧图完整保留。原始JSON包含消融、反序复核、分阶段插桩、输入和索引哈希。实现及正确性提交 `1a7c7e8` 已推送。构建准备仍依赖工作区已有build优化，其哈希留存，未隐式提交其他任务文件。


## 13. 第五轮：warp内评分/top-10与D256（2026-10-10）

用户已确认LAION/SIFT同卡独立进程串行，继承第三轮tile/context，仅比较warp归属调整、D256及组合；D256只测LAION，完整协议在`V100/query_optimization/20261010_warp/PROTOCOL.md`。先三档诊断再固定胜出配置全部预算回归，未改变搜索预算、精度、量化或索引。

- 独立`warp_v5.cu`：产生16行点积的warp继续完成这16行的评分和有序top-10，由lane0..15持有结果；只将WMMA结果store后的block barrier替换成warp同步。候选/查询装载前后的跨warp保护屏障保留。原候选顺序和同分优先规则保持。
- D256提供每轮256维的加载块，WMMA仍按16维升序累加；LAION q64共享内存约44KiB（原full-D84KiB）。q32从D128的14KiB升至26KiB，减少维度块/同步次数可能与并发下降互相抵消，需实测。
- 代码已实现，726项正确性与memcheck通过，147项racecheck/synccheck通过，均零错误/竞争；GPU6上LAION→SIFT串行正式队列已完成，结论见下节。原版及前四轮实现保持，默认reference。


### 13.1 第五轮正式结论

GPU6先LAION后SIFT，独立进程串行完成：LAION30条消融＋264条全预算记录，SIFT18条消融＋125条全预算记录。每batch分别44/25个历史预算。LAION14组、SIFT22组计时波动或回退触发反序复核，原始组/复核组全部保留合并。七个索引张量哈希与P0一致，所有已测候选的ID/分数/Recall与reference一致，0无效/重复ID，监测未见同卡其他任务。

| 场景 | warp候选全预算相对第三轮 | 最终处理 |
|---|---|---|
| LAION1000 | 中位+0.52%；4/44点回退，最差−1.15% | 保留第三轮q32/D128/context |
| LAION10000 | 中位+1.71%；全部44点提升0.14%–2.11% | 接纳`scan_v5_q64_warp`，不启用context |
| SIFT1000 | 中位+0.61%；6/25点回退，最差−3.83% | 保留第三轮q64/full-D/context |
| SIFT10000 | 三档诊断几何均值+0.51%，最低−0.51%；未进入新候选全网格 | 保留第三轮q64/full-D/context |

LAION1000回退top_c=12/40/176/224（其中176/224位于约.95–.96 Recall）；SIFT1000回退top_c=80/96/192/224/768/1024。小幅正负变化可能包含计时波动，当前证据不支持稳定全场景收益，按已确认的保守规则接纳。每batch固定一个最终配置，没有逐点拼接不同后端。

D256及D256+warp的三档诊断几何平均变化：LAION1000 **−14.18%/−13.38%**，LAION10000 **−4.16%/−3.39%**，均未胜出，不进入完整网格。SIFT按协议跳过D256性能测试。

### 13.2 性能、验证及产物

最终配置相对最初原版累计QPS中位倍率：LAION1000/10000 **2.459×/1.523×**，SIFT **1.738×/1.968×**；大部分来自前三轮，本轮新增收益仅LAION10000的1.71%。Recall≥.95最快实测点：LAION **74.6k/58.9k**，SIFT **384.7k/1075.2k**；历史CAGRA **92.9k/107.5k、895.0k/1217.1k**。实际Recall不同、其他baseline未同场重测，尚未整体超过CAGRA。原Recall上限与搜索预算保持。

726项正确性及memcheck零错误；147项racecheck/synccheck零竞争/错误，覆盖新增D272尾块。`VALIDATION.json`核验来源/索引哈希、完整预算、QPS算术、图表来源及同卡串行。context准备LAION0.549ms/SIFT0.598ms、3.838MiB，计入build/load，无新三次构建结论。插桩诊断针对诊断胜出候选，不一定是最终接纳者；周期比例不当作墙钟分解。

目录`V100/query_optimization/20261010_warp/`含REPORT、完整JSON/log、监测、反序复核、SUMMARY/RECALL_TARGETS/PLOT_SOURCES/VALIDATION及两张新PNG：`QPS_RECALL_BEFORE_AFTER.png`、`QPS_RECALL_5METHODS.png`。原图保留，T2I及其他baseline沿用历史。原版/前四轮源码保留，默认reference；实现及安全验证提交`d9a4010`已推送。

### 13.3 下一步建议（尚未实现/验证）

本轮同步与维度块微调收益有限，继续细调的优先级降低。更值得研究：

1. **候选块复用**：尝试每轮32/64候选，在相同query装载后进行更多点积，减少重复装载、循环和同步。保持候选按原顺序评分及有序插入，避免改变同分规则；需检查额外accumulator/shared/寄存器是否降低并发，先正确性再完整查询计时。
2. **量化码解码指令**：分析uint8→half的转换开销，考虑对0–255精确等价的打包转换；不改量化位宽、评分精度或累加顺序。先覆盖所有码值、尾块和同分测试，再验证实际收益，不凭静态指令数声称加速。

新候选形状/实现开关与性能网格尚未确认，本轮未继续扩测。若继续，沿用当前每场景接纳配置作对照，完整计入新增准备成本，保留所有负结果。


## 14. 当前接纳实现重新 profiling 完成（2026-10-11）

用户确认重新分析LAION/SIFT各1M、同一V100、独立进程串行；两个batch、历史Recall≥.90/.95/.98三个预算，共12配置点。GPU6完成原版/当前接纳版24条记录，索引七张量指纹与P0一致，所有返回ID、分数、Recall一致。计时仍为预热2次＋3×3；新增诊断不计正式QPS。当前接纳配置保持第五轮结论，无新查询实现。

### 14.1 实测瓶颈

| 场景 | 扫描event占比（三档） | ≥.95实测warp占用率 | ≥.95 DRAM读吞吐 | ≥.95主要停顿 |
|---|---:|---:|---:|---|
| LAION batch1000 | 90.3%–97.0% | 30.58% | 44.4GB/s | 同步35.8%、执行依赖28.9% |
| LAION batch10000 | 96.5%–98.4% | 6.25% | 12.2GB/s | 执行依赖64.0%、访存依赖29.1% |
| SIFT batch1000 | 75.7%–81.2% | 23.64% | 73.1GB/s | 同步45.3%、执行依赖25.8% |
| SIFT batch10000 | 79.4%–90.6% | 24.58% | 27.5GB/s | 执行依赖47.8%、同步26.9% |

Event包含CPU发射间隙，CUPTI纯kernel时间另列。硬件数据来自nvprof12.4.127对相同扫描输入的独立预热后回放，四组≥.95代表点各17指标；不用于QPS，未采集原版硬件counter。Stall是发射停顿分布，不是墙钟占比。Tensor指标均为工具类别Low (1)，不等于精确10%；SM activity接近100%也不代表计算饱和。

LAION大batch仍为84KiB shared/128线程block，实测约6.25%占用率支持单block驻留限制。四组local load/store transactions均0。Shared efficiency约9.7%–14.2%，提示需检查共享内存事务，但不能直接确定bank冲突或定位源代码行。没有达到DRAM带宽/Tensor算力上限的证据。

SIFT小batch有效WMMA计算比例为58.6%/74.6%/85.3%（top_c20/40/80），稀疏任务空槽明显；LAION大batch相应96.1%–98.0%，其主要问题不能归为尾块浪费。LAION小batch≥.95逻辑query装载约4.9GB，硬件总DRAM读约0.60GB、L2读取命中91.1%，说明大量读取由cache承接，需研究指令和等待，而非假定显存带宽饱和。

### 14.2 新优先级（尚未实施）

1. **LAION大batch扫描布局/驻留与依赖链**：分析shared operand padding/swizzle、紧凑query驻留或候选块复用，提高有效并发。当前D128/D256重复装载负结果保留，不直接重复旧网格。
2. **LAION小batch候选分块复用**：减少每16候选重复加载query及同步，考虑32/64候选块，必须权衡额外寄存器/shared，保持原候选、累加顺序和同分规则。
3. **SIFT稀疏query任务组织与稳定top10**：先减少空warp/全块等待，再考虑选择算法。简单缩小tile和第四轮协作评分之前无稳定收益，下一步需要具体新组织方式及独立消融。
4. **任务整理/最终merge**：SIFT小batch routing约0.30ms可优化，但全部扫描外event开销完全消除的理想上限仅1.23–1.32倍；LAION大batch仅1.02–1.04倍。优先级低于扫描内部。

上述为证据支持的优化方向，不保证实现必然加速；具体新实现/评测网格仍按AGENTS.md先确认。本轮保留原版及当前后端，不扩搜索预算、不重测CAGRA，不生成仅三预算点的完整QPS曲线。

### 14.3 交付与检查

`V100/query_optimization/20261011_reprofile/`：REPORT.md、STAGE_TIMES.csv、QUERY_STAGE_TIMES.png、LAION/SIFT原始JSON/log/GPU监测、24份压缩CUPTI trace、四组counter CSV/JSON及HARDWARE_COUNTERS.json、VALIDATION.json、PRODUCTION_PRESERVATION.json。仅PNG、历史图保留。

入口`baseline/profile_query_accepted.py`/`run_query_reprofile.sh`；硬件回放`profile_query_counters.py`/`run_query_counters.sh`；审计/报告`draw/draw_query_reprofile.py`。诊断输入快照保存在`/tmp/lwx_query_profile_20261011/`，含真实量化数据，禁止提交Git；可由固定索引诊断重新生成。语法、24条计时算术/正确性/来源/串行/GPU独占采样及四组硬件回放校验均通过。


## 15. 第六轮：16维块布局与候选/结果缓冲复用（2026-10-11）

用户明确同意首轮仅LAION1M、batch10000，独立query/cosine精确GT/k10、单空闲V100；先历史top_c79/180/512消融，再固定胜出配置重放全部44历史预算。原版、当前v5 q64、v5 q32对照，以及q32/q64的新layout、layout+alias，共7配置。协议见`V100/query_optimization/20261011_layout/PROTOCOL.md`。小batch和SIFT性能暂不扩展。

独立`layout_v6.cu`：

- query和candidate按16维块优先布局，WMMA两个输入的leading dimension变成16，逻辑输入及升序16维累加不变。
- alias开关在所有warp读完candidate后增加block屏障，复用候选共享缓冲存放点积结果；原评分后的屏障保护下轮写入。q32/D512从50降至48KiB，q64从84降至80KiB。q32可能容纳2block/SM，但新增同步和布局写入成本需要实测，资源值不能代替实际占用率。
- 静态编译寄存器layout71、alias72，栈均0；原版及前五轮CUDA源码完整保留，统一接口仅增加显式v6分派，无数据集名称硬编码，默认reference保持。

366项边界、同分、非默认stream和插桩输出检查通过，memcheck零错误；75项racecheck/synccheck子集均零竞争/错误。GPU6被其他作业占用后选GPU5，百万规模配对评测已完成，完整网格结论见15.1节。所有计时包含任务准备、扫描与GPU topk，静态准备不算免费；不重测baseline。


### 15.1 第六轮正式结论：接纳q32布局＋alias

GPU5完成21条消融＋132条全预算记录（原版/v5/新候选各44预算），七张量索引指纹与P0一致，全部ID/分数/Recall一致，0无效/重复ID。3个消融组因对照回退触发反序复核；所有原始和复核计时合并保留，完整回归无新增异常组。GPU采样未发现同卡其他计算进程。

- 最终接纳`scan_v6_q32_alias`，无context。相对同卡配对v5 q64，全44预算QPS提升**71.46%–99.50%，中位72.65%**，0回退；该范围包含Recall低于图中0.85的历史预算。对最初原版累计中位**2.657×**，不可全部归因本轮。
- 消融相对v5 q64的三预算几何均值：v5 q32为0.615×，v6 q32 layout为0.945×，q32 alias为1.726×，q64 layout为1.669×，q64 alias为1.693×。q64布局本身已有明显收益；q32需配合缓冲复用才胜出。布局及资源复用的效果有消融支持，但尚未对新kernel采集硬件counter，不把两block容量当实测occupancy。

| Recall门槛 | 最初原版QPS | 上一版v5 QPS | 本轮v6 QPS | 历史CAGRA QPS | Ours实际Recall | CAGRA实际Recall |
|---|---:|---:|---:|---:|---:|---:|
| ≥.90 | 81.8k | 128.8k | **221.5k** | 218.7k | .90048 | .90286 |
| ≥.95 | 37.6k | 59.0k | **101.3k** | 107.5k | .95010 | .95012 |
| ≥.98 | 14.3k | 20.6k | **35.8k** | 31.3k | .98029 | .98493 |

CAGRA为历史测量，门槛两侧实际Recall不同，尤其.98组；本轮不能宣称整体或严格等Recall胜出CAGRA。.95附近差距已明显缩小，Ours仍约低5.7%。原Recall上限约.98703保持，算法/搜索预算不变。

366项正确性、memcheck零错误、75项racecheck/synccheck零竞争/错误；`VALIDATION.json`校验数据/源码/索引、完整预算、QPS算术、最终选择与图表来源。原版及前五轮源码保留，默认reference；该新后端需显式选择，未擅自改变其他场景配置。

`V100/query_optimization/20261011_layout/`完整保存REPORT/SUMMARY/RECALL_TARGETS、原始LAION JSON/log/GPU监测、消融/反序复核、资源统计与安全证据。两PNG：`QPS_RECALL_BEFORE_AFTER.png`（LAION大batch原版/最终两线，k刻度）和`QPS_RECALL_5METHODS.png`（仅LAION大batch Ours更新，其他panel与baseline均历史；来源哈希可追溯）。实现与安全验证提交`9f07f80`已推送。

后续先确认LAION小batch/SIFT网格，验证共享布局能否复用；LAION小batch当前D128，与本轮full-D不同，不能直接外推收益。候选块复用和SIFT稀疏任务组织继续按既定顺序推进，具体实现和性能网格仍需确认。


## 16. 第七轮：布局迁移至LAION小batch与SIFT（2026-10-11）

用户提出扩展LAION小batch/SIFT/T2I，明确确认时选择“先只测LAION小batch与SIFT”；T2I暂缓。协议为`V100/query_optimization/20261011_transfer/PROTOCOL.md`。

LAION1M/batch1000、SIFT1M/batch1000及10000，同一GPU5、独立进程LAION→SIFT串行。各数据集固定索引、独立query、cosine精确GT/k10；原版/现有接纳版/v6 q32与q64的layout和alias共6配置。保持现有context（LAION小batch当前v3 q32/D128，SIFT当前v3 q64），三预算消融后固定胜出配置全44/25历史预算；计时和全预算无回退接纳标准不变。

本轮复用未修改且源码SHA一致的v6安全证据，新增16项128/512维context组合检查及memcheck均通过。百万规模串行评测已完成，正式结论见16.1节。新增入口`benchmark_query_round7.py`、`run_query_round7.sh`，不修改CUDA和默认后端；报告/两PNG/来源审计独立输出，保留历史结果。


### 16.1 第七轮完成：接纳SIFT两个batch，LAION小batch保留v3

GPU5独立进程串行完成LAION→SIFT。共54条消融＋282条全预算记录（LAION44×3、SIFT25×3×2）；LAION17组/SIFT13组触发反序复核，初始和复核全部保留并合并，未挑选最快计时。GPU采样没有同卡其他计算进程。七张量索引指纹、GT/输入来源均与P0一致，所有被测候选ID、分数、Recall一致，无非法/重复ID。

| 场景 | 新候选 | 全预算相对当前版QPS变化 | 中位变化 | 接纳结论 |
|---|---|---:|---:|---|
| LAION batch1000 | v6 q32 alias + context | −9.35%至+15.31% | +6.55% | 14点回退，保留v3 q32/D128 + context |
| SIFT batch1000 | v6 q32 alias + context | +37.48%至+57.02% | **+45.48%** | 全25预算通过 |
| SIFT batch10000 | v6 q64 alias + context | +32.68%至+88.96% | **+71.98%** | 全25预算通过 |

LAION回退集中top_c=8/12/16/20/24/28/32/40/42/43/44/48/56/64，对应Recall .6221–.8860；其中5点在.85显示区间内。中高预算有收益，但不满足本轮全预算无回退约定，整条曲线保留v3，不逐点拼接。SIFT共享同一v6 kernel，通过query tile配置适配batch，未按数据集名称硬编码或自动替换默认reference。

| 场景（Recall≥.95最快实测点） | 当前版QPS | 最终QPS | 历史CAGRA QPS | 最终/CAGRA实际Recall |
|---|---:|---:|---:|---|
| LAION batch1000 | 74.3k | 74.3k | 92.9k | .95210/.95220 |
| SIFT batch1000 | 397.5k | **570.4k** | 895.0k | .95770/.96360 |
| SIFT batch10000 | 1100.2k | **1718.4k** | 1217.1k | .95076/.95702 |

SIFT大batch在.95门槛吞吐高于历史CAGRA，但实际Recall不同且未同场重测；.98门槛Ours772.2k/Recall .98160，CAGRA795.1k/.98066，尚不能宣称整段超过CAGRA。原Recall上限LAION1000 .98740、SIFT1000 .98670/SIFT10000 .98553不变。

366项既有v6安全测试源码哈希复核通过，新增16项context集成正确性与memcheck零错误。静态context3.838MiB，准备LAION0.562ms/SIFT0.522ms，计为build/load额外成本；没有新三次build性能结论。`VALIDATION.json`核对输入/GT/索引/源码、选择规则、计时算术、全预算正确性和串行/GPU监测/绘图来源，结果通过。

交付`V100/query_optimization/20261011_transfer/`：REPORT/SUMMARY/RECALL_TARGETS、两数据集JSON/log/GPU采样、context安全记录、协议、来源与审计；两PNG为原版/最终两线图（LAION大batch明确复用第六轮）和五方法汇总（T2I/baseline历史），旧图保留。T2I按用户最新选择暂缓。

下一步优先研究LAION小batch候选分块复用、适配D128的布局与低密度任务开销；SIFT新布局已有稳定收益，可先保留，继续优化前需重新衡量扫描与任务准备占比。上述新实现/性能网格及T2I扩测需另行确认；本轮不扩测。


## 17. 第八轮：T2I当前查询后端迁移（2026-10-11）

用户在第七轮结束后要求继续T2I，恢复此前列明的T2I 1M/batch1000及10000、reference/v5 q64/四个v6候选网格。T2I此前正式查询仍为reference，故以reference为接纳基线，v5为对照候选。均不启用context，沿用独立query/cosine精确GT、k10、原manual计时、预热2次＋3×3。同索引先top_c24/48/160消融，再固定每batch胜出配置全25历史预算；无新搜索预算或CUDA修改。GPU5运行两个batch，其他baseline不重测。协议及结果在`V100/query_optimization/20261011_t2i/`，入口`benchmark_query_round8.py`、`run_query_round8.sh`。完整结论见17.1节。


### 17.1 第八轮完成：T2I两个batch均接纳q32布局＋缓冲复用

同一GPU5/同一索引完成36条消融＋150条完整预算记录（reference/v5/胜出v6×25预算×2batch），4组异常或回退反序复核合并保留。索引七张量、输入及GT元数据与P0一致，全部ID/分数/Recall一致、0非法/重复ID；采样未见同卡其他计算进程。既有v6安全证据源码SHA复核、全预算接纳与计时/图表来源审计通过，未修改CUDA。

| Batch | 最终配置 | 全25预算QPS相对原版倍率范围 | 相对原版中位 | 相对v5 q64对照中位 |
|---|---|---:|---:|---:|
| 1000 | scan_v6_q32_alias，无context | 2.106–2.796× | **2.207×** | 1.668× |
| 10000 | scan_v6_q32_alias，无context | 2.098–2.887× | **2.721×** | 1.685× |

两个batch全预算无回退。T2I此前接纳版是原版，故倍率是已有多轮优化在T2I上的累计收益；不能全归因于本轮布局。原Recall上限保持.98900/.98796，未达到.99。没有新静态缓存、默认reference及全部历史实现保留，最终配置需显式启用。

| Batch | Recall门槛 | 原版QPS | 最终QPS | 历史CAGRA QPS | Ours/CAGRA实际Recall |
|---|---:|---:|---:|---:|---|
| 1000 | ≥.90 | 157.2k | 342.2k | 465.4k | .91150/.90000 |
| 1000 | ≥.95 | 139.6k | **304.3k** | 217.6k | .95390/.95060 |
| 1000 | ≥.98 | 73.7k | 172.7k | 58.0k | .98040/.98990 |
| 10000 | ≥.90 | 469.5k | 1190.6k | 448.1k | .91114/.90737 |
| 10000 | ≥.95 | 271.7k | **718.9k** | 134.8k | .95030/.95803 |
| 10000 | ≥.98 | 94.3k | 256.2k | 84.4k | .98054/.98144 |

门槛两侧实际Recall不同，尤其小batch .98和大batch .95，且CAGRA未同场重测；不要将倍率称为严格等Recall优势或全面超过。曲线展示当前实测点间连线，不补造数据、不延伸至.99或1.0。

目录`V100/query_optimization/20261011_t2i/`包含协议、T2I原始JSON/log/GPU监测、REPORT/SUMMARY/RECALL_TARGETS、PLOT_SOURCES/REFERENCE_PRESERVATION/VALIDATION。两PNG包含三数据集最新接纳配置：T2I本轮，LAION/SIFT第六/七轮；全部baseline历史、逐panel来源SHA，旧图保留。当前三数据集/两个batch的最新版迁移验证已齐备；后续优先解决LAION小batch新布局低预算回退，再按新确认协议考虑同场CAGRA复测或新版kernel profiling。


## 18. 当前接纳v3/v6再profiling完成（2026-10-11）

用户确认LAION1M、GPU5固定P0索引，batch1000的77/176/512及回退点43/64，batch10000的79/180/512；原版对比当前接纳版，并加小batch43/64/176的未接纳v6诊断。19条正式计时、19份CUPTI trace、4组17项nvprof counter均完成；ID/分数/Recall一致、输入/GT/索引/源码审计通过，GPU采样未见其他同卡计算进程。6条记录有反序复核，所有组保留合并。没有修改查询kernel或替换接纳配置。

- **扫描依然占主导**：小batch扫描event88.8%–96.9%（含回退点），大batch94.0%–97.2%；约.95点正式QPS73.9k/101.3k。正式计时与event、clock64、CUPTI、nvprof replay严格分开。
- **大batch布局提高并发已有实测支持**：v6 c180 warp占用12.45%、shared48KiB，历史v5为6.25%/84KiB（非同场）。当前执行依赖停顿38.2%、同步34.1%、DRAM读21.3GB/s；未见达到带宽上限的证据。下一步优先寄存器预取候选，保留48KiB，不盲目增加shared双缓冲；编译寄存器/溢出和实际加速待验证。
- **小batch回退复现**：v6相对v3在c43/64为−4.48%/−0.76%，c176为+7.64%。c43占用率v3/v6为29.54%/12.32%，shared14/48KiB，WMMA有效比例均67.4%。并发与装载减少之间有取舍，仍保留v3整条曲线，不按点拼接。优先在D128路径单独迁移16维块布局，再独立研究32候选复用query片段；不能重复此前已失败的full-D驻留方案。
- **后续顺序**：大batch候选预取 → 小batch D128布局及候选复用 → 同步/评分 → 任务准备/merge。大batch约.95扫描外event仅3.9%，理想全部消除上限约1.041×，不足以凭调度优化保证追平CAGRA。候选预打包可作后备方向，新增准备/内存必须报告。
- 所有下一步均为待验证假设，未实施、未启动新性能网格。正式验收仍要求同索引ID/分数/Recall一致、固定胜出配置全历史预算无回退；最终超过CAGRA需同场重测。当前大batch约.95距历史CAGRA尚需约6.1%吞吐提升，小batch约25.7%。

完整报告与详细落地顺序：`V100/query_optimization/20261011_layout_reprofile/REPORT.md`、`ANALYSIS.md`。分阶段图`QUERY_STAGE_TIMES.png`、`STAGE_TIMES.csv`，原始JSON/trace/counter与`VALIDATION.json`均保留；本轮诊断点不替代此前完整QPS–Recall曲线。context0.575ms/3.838MiB归build/load，无新三次build结论。复现`baseline/run_query_layout_reprofile.sh`，输入快照仅/tmp本地。


## 19. 第九轮：候选寄存器预取（2026-10-11）

用户已确认LAION1M/batch10000，原版/v6 q32 alias/v7 q32预取，无context；先79/180/512消融，再固定候选完整44历史预算，包含全部query预处理/任务准备/扫描/最终topk，异常或回退反序复核。固定同P0索引，cosine精确GT/k10、预热2次＋3×3，只有全预算无回退才接纳；不重测baseline、不扩小batch或其他数据集。

已实现独立`prefetch_v7.cu`：每线程16个uint32预取下一组16候选，当前组照原顺序执行WMMA和稳定top-10。shared保持48KiB，D512/Q32专用；默认reference及全部历史CUDA保留。编译生产寄存器125（v6为72）、stack/local均0；不能凭预取或无spill预判加速。16项正确性/完整memcheck通过，7项focus racecheck/synccheck零竞争/错误。GPU5正式配对评测已启动，结果待归档。

目录`V100/query_optimization/20261011_prefetch/`，协议`PROTOCOL.md`。本轮会保留全部候选失败点；小batch D128布局留到后续独立网格。

### 19.1 第九轮完成：LAION大batch预取版接纳

GPU5已完成9条消融＋132条完整预算记录（3配置×44历史top_c）；没有触发异常/回退反序复核。七张量索引、输入/GT与P0一致，全部ID/分数/Recall一致、0非法/重复ID；GPU采样无其他同卡计算进程。16项正确性/完整memcheck、7项focus racecheck/synccheck全部通过，来源/计时/选择规则/绘图来源审计通过。

接纳`scan_v7_q32_prefetch`，无context；相对同场v6全44预算提升**40.35%–46.46%，中位44.99%**，0回退。相对最初原版中位3.870×是累计收益。默认reference与所有历史CUDA保留，新增后端显式启用且仅支持D512/Q32/k10。原Recall上限.98703保持。

| Recall门槛 | 同场v6 QPS | 新版QPS | 历史CAGRA QPS | Ours/CAGRA实际Recall |
|---|---:|---:|---:|---|
| ≥.90 | 221.4k | **323.5k** | 218.7k | .90048/.90286 |
| ≥.95 | 101.1k | **146.7k** | 107.5k | .95010/.95012 |
| ≥.98 | 35.8k | **51.2k** | 31.3k | .98029/.98493 |

.95点比历史CAGRA吞吐高约36.5%，但尚未同场重测；.98门槛两侧实际Recall差异明显，不能按此宣称严格同Recall或全区间超过。高Recall尾部仍有差距且CAGRA可达到更高Recall。

预取＋D512固定循环展开整体实现有实测收益；生产寄存器125（v6为72）、stack/local0，shared保持48KiB。本轮未单独分离预取/特化收益、未采集新硬件counter，不预判占用率变化。没有新增静态准备需求；runner历史context0.611ms/3.838MiB单列且查询不用，无新三次build性能结论。

产物`V100/query_optimization/20261011_prefetch/`含REPORT/ANALYSIS、SUMMARY、RECALL_TARGETS、三PNG、raw计时/监测、资源及安全证据、VALIDATION。五方法图仅更新LAION大batch Ours，其余保留最近接纳版与历史baseline，不覆盖旧图。

更新下一步顺序：先将现成D512预取后端在LAION小batch与当前v3比较（含43/64回退点），如果未稳定胜出，再独立落地D128布局/候选复用；另安排CAGRA同场复测。SIFT/T2I维度需要独立实现。上述新网格仍待确认，本轮未扩测。


## 20. 第十轮完成：LAION小batch与SIFT寄存器预取迁移（2026-10-11）

用户确认LAION 1M/batch1000与SIFT 1M/两个batch串行验证，GPU5独立进程，各自固定P0索引；沿用cosine精确GT、k10、预热2次＋3×3、全部历史预算及全预算无回退接纳规则。39条消融＋282条完整预算记录完成。LAION44档、SIFT各25档；优化版沿用context，无新增搜索预算或baseline复测。

### 20.1 实测结论

| 场景 | 相对上一接纳版中位提升 | 全预算提升范围 | 相对最初原版中位倍率 | Recall上限 |
|---|---:|---:|---:|---:|
| LAION/1000 | 62.11% | 40.54%–73.44% | 3.967× | 0.98740 |
| SIFT/1000 | 5.28% | 1.99%–12.29% | 2.716× | 0.98670 |
| SIFT/10000 | 11.18% | 10.64%–12.46% | 3.718× | 0.98553 |

三个场景全历史预算均无回退，全部ID/分数/Recall与同索引原版一致；分别接纳LAION小batch v7 q32、SIFT小batch v8 q32、大batch v8 q64，均沿用context。

LAION小batch在top_c=43/64也通过验证。这里的62.11%是从v3 D128路径迁移到v7 D512完整实现的收益，包含布局、全维处理和预取等差异，不能全部归因于独立预取操作。SIFT v8沿用D128布局，共同加入寄存器预取及固定循环展开；未单独隔离两者贡献。

SIFT大batch的v8 q32诊断几何均值仅0.963×当前q64，最终固定选择v8 q64，未把不同后端按点混合。SIFT16组反序复核包括13组时间波动、3组q32候选回退，合并保留全部计时组。LAION无触发复核。

LAION小batch在Recall约.9521的122.5k QPS高于历史CAGRA约.9522的92.9k；SIFT小batch仍低于CAGRA，大batch在多个Recall门槛高于其历史点。最终确认相对CAGRA优势还需要同场评测；高Recall尾部及上限差异保留，未外推到.99。

新增D128 v8生产/诊断均96寄存器、stack/local为0；共享内存动态分配Q32=12KiB、Q64=20KiB。资源值不等同于实测occupancy，本轮未新增硬件计数器。原版与历史CUDA保留，默认reference不变。

后续建议优先对当前接纳版与CAGRA进行同场比较，再针对SIFT小batch采集扫描/评分/任务准备占比，决定是否做候选复用或任务组织。新profiling/性能范围另行确认，本轮任务已完成。

47项正确性/完整memcheck、20项focus racecheck/synccheck、6项实际context集成/完整memcheck均通过；索引七张量/输入/GT与P0一致，0非法/重复ID，无同卡其他计算进程采样。context各3.838MiB，准备LAION0.495ms/SIFT0.514ms单列build/load，无新三次build结论。

产物`V100/query_optimization/20261011_prefetch_transfer/`含原始JSON/log/GPU采样、协议、资源/安全/来源审计、REPORT/ANALYSIS、三PNG。原版/最终图LAION大batch沿用第九轮；五方法图T2I采用第八轮，baseline历史，逐panel文件SHA可追溯。旧图保留。

## 21. SIFT v8小batch再profiling及下一轮（2026-10-11）

已完成用户批准的SIFT1M/batch1000/top_c20/40/80原版/v6/v8诊断，GPU5固定P0索引。完整结果见`V100/query_optimization/20261011_sift_reprofile/REPORT.md`与`ANALYSIS.md`。v8扫描event63.3%–71.8%，routing .287–.298ms；内部评分/top10/等待61%–63%，硬件同步停顿55.6%–64.7%。分阶段event、插桩周期和stall是不同口径，不相加；当前仍未见带宽饱和证据。

优先实现独立v9 q32/64线程：将4个warp改为2个，每线程8个uint32预取，shared12KiB不变，保留候选范围、累加与稳定top10规则。该方向源于当前q32最多2个warp计算，其余参与装载的资源取舍。随后优化任务整理（约14%–19%的event时间），再研究稳定top10算法。新候选先安全测试，再按用户已确认网格与reference/v8配对测3预算和全25预算；全预算无回退才接纳，负结果完整保存。不扩数据集或重测CAGRA。

### 21.1 首项优化完成：SIFT q32采用64线程（v9）

已按用户确认完成GPU5/SIFT1M/batch1000，同P0索引与cosine GT；9条消融＋75条全25预算记录，15组反序复核合并保留。ID/分数/Recall全部一致、0非法/重复ID，来源/计时/预算/接纳规则审计通过，无同卡其他进程采样。接纳`scan_v9_q32_t64`＋context，全25档相对同场v8提升**2.71%–12.00%，中位7.12%**，0回退；原版累计中位2.906×。约Recall .906/.9577/.9806，新版QPS **722.7k/645.0k/510.3k**，同场v8为696.5k/610.1k/476.4k。Recall上限.98670保持。

shared12KiB不变、生产寄存器96→124、64线程/块、stack/local0；性能收益已测，未新增v9硬件counter，不能声称实测occupancy提高。context .548ms/3.838MiB单列，无新增静态缓存或fresh build结论。默认reference、v8与所有历史CUDA保留；未扩其他数据集/batch。

实现复核修正了仅PROFILE诊断分支的4项输出循环，初始错误版本及所有原始结果保存到`20261011_sift_twowarp_precheck_archive/`，从最终接纳/绘图排除。修正后完整重跑16项正确性/memcheck、7项racecheck/synccheck、2项context正确性/memcheck及全部25预算。正式产物`V100/query_optimization/20261011_sift_twowarp/`含三PNG、完整raw、REPORT/ANALYSIS/VALIDATION；五方法汇总只替换SIFT小batch，其他Ours与baseline来源SHA可追溯。

SIFT小batch仍低于历史CAGRA，下一步优先任务整理融合：固定2000簇的GPU计数/前缀和/分发，减少query/rank生成、sort/gather/unique等调用及临时张量。保留每query候选覆盖、簇rank与分数映射、稳定tie规则，新增准备计时；方案待实现，新性能网格需确认。


## 22. 任务准备融合完成（2026-10-11）

用户确认SIFT1M/batch1000、同P0索引、cosine精确GT/k10、原版/当前v9/新v9路由融合；GPU5独占，c20/40/80诊断后全25历史预算。9消融＋75全预算记录完成，17组反序复核全部合并保留。任务工作区分配纳入查询计时；context .627ms/3.838MiB单列，无新增静态准备或fresh-build结论。

三个CUDA kernel实现簇计数、前缀和、query/rank/score分发，替换sort/gather/unique整理。扫描kernel不变；原子分发改变同簇query顺序，各query候选顺序、簇rank和同分规则保持。所有被测ID/分数/Recall完全一致、无非法/重复ID，P0索引七张量与GT一致。28项正确性/memcheck、7项racecheck/synccheck通过；GPU采样无其他计算进程，源码/计时/绘图来源审计通过。

接纳SIFT小batch `scan_v9_q32_t64`＋`RABITQ_QUERY_ROUTING=histogram`＋context。全25档比同场旧路由v9提升**4.04%–34.50%，中位19.73%**，0回退；比最初原版累计中位3.348×。约Recall .906/.9577/.9806，旧v9为663.9k/643.1k/482.0k，新版本为**892.9k/795.0k/588.6k**。Recall上限.98670不变。历史CAGRA对应门槛1328.2k/895.0k/574.8k，实际Recall .9175/.9636/.9873；不能称严格等Recall或同场胜出。

原版默认路径、全部历史CUDA保留，组合结果标签`scan_v9_q32_t64_histogram`不是单独扫描后端。原路由和新路由显式开关，其他场景配置不变。本轮路由支持最多2048簇、k10；新增工作区每次计时。整体收益包括任务整理和分发排列变化，未单独归因。

产物`V100/query_optimization/20261011_sift_routing/`：REPORT/ANALYSIS/PROTOCOL、全部计时与安全检查、VALIDATION、原版/最终两线图、上一版/候选两线图、五方法汇总图。历史图保留，baseline没有重测。

下一步先迁移验证SIFT大batch与LAION两batch（性能网格待确认），再对SIFT小batch剩余扫描/稳定top10做定点诊断，另安排CAGRA同场比较。大batch可能有原子冲突或排列影响，本轮接纳不自动扩展其他场景。


## 23. 任务准备融合迁移准备（2026-10-11）

用户要求SIFT大batch、LAION/T2I两batch。原CUDA和路由实现保持0de5f69；新增63项迁移正确性/memcheck、17项focus racecheck/synccheck通过，验证D128 v8 q64、D256 v6 q32、D512 v7 q32及context组合。评测runner `benchmark_query_round13.py`、串行脚本、三图报告和完整来源审计已准备。

拟固定P0/独立query/cosine GT/k10，先SIFT大batch c20/32/96、LAION小/大c77/176/512与79/180/512、T2I两batch c24/48/160，再全25/44预算，保持各场景现有backend/context，仅切换路由；沿用2次预热＋3×3与全预算无回退接纳。具体网格已获得用户明确确认，GPU5串行正式测量已完成，结论见23.1节。协议和安全产物在`V100/query_optimization/20261011_routing_transfer/`。按已确认网格串行执行、归档正负结果，再决定各场景是否接纳。


### 23.1 迁移正式评测完成：五个场景全部接纳

GPU5完成SIFT→LAION→T2I独立进程串行验证，45消融＋489完整预算记录。3组反序复核（LAION1、T2I2）全部合并保留；全部历史预算均正向，无逐点拼接。索引七张量/GT/源码SHA和GPU独占采样通过审计，ID/分数/Recall全部一致、0非法/重复ID。正式测量未修改扫描、路由CUDA或索引。

| 场景 | 相对同场现有版中位提升 | 全预算提升范围 | 原版累计中位倍率 |
|---|---:|---:|---:|
| SIFT/10000 | **4.73%** | 2.40%–13.41% | 3.877× |
| LAION/1000 | **4.41%** | 0.97%–13.61% | 4.141× |
| LAION/10000 | **1.23%** | 0.80%–6.62% | 3.915× |
| T2I/1000 | **7.08%** | 1.80%–13.64% | 2.434× |
| T2I/10000 | **2.26%** | 1.47%–9.06% | 2.756× |

三个数据集两种batch现在均可显式使用histogram路由；SIFT小batch沿用第十二轮，其他五场景接纳本轮。原backend/context设置保留，默认reference不变，未按数据集名字自动选择。

约Recall≥.95门槛的最终QPS：SIFT大batch2020.2k；LAION小/大126.9k/148.5k；T2I小/大333.5k/729.4k。LAION实际Recall .95210/.95010，对比历史CAGRA .95220/.95012的92.9k/107.5k，吞吐约高36.6%/38.2%；baseline尚未同场复测。其他场景两侧实际Recall也不同，不称全区间严格等Recall优势。

63项正确性/memcheck、17项racecheck/synccheck通过。context各3.838MiB，SIFT/LAION/T2I准备.539/.646/.559ms，按既有模式仅SIFT大和LAION小查询使用；本轮无新fresh-build结论。全部动态工作区计入查询。LAION大batch仅+1.23%，增益有限；本轮没有新profiling/counter，不能将结果归因于某个单独kernel指标。

产物`V100/query_optimization/20261011_routing_transfer/`含完整raw、REPORT/ANALYSIS/VALIDATION、三PNG。五方法图更新本轮五场景，SIFT小batch第十二轮，baseline历史。下一步优先最新版SIFT小batch扫描/top10及LAION扫描/合并的定点profiling，再决定新实现；另安排同场CAGRA。新性能网格仍需确认。
