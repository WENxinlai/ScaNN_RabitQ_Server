# 项目版本演进与实验决策记录

更新日期：2026-11-28。核对范围：本地 Git 历史从首次快照 `481a3ab` 到本次整理前 HEAD `3bd47fe`，以及工作区内实验报告、验证文件和记忆文档。提交日期是归档日期，实际测量日期以运行目录及原始记录为准。

本文回答“改了什么、为什么改、验证到了哪里、哪些方案没有接纳”。具体实验数值、完成/待办清单和图表见 [experiment_results.md](experiment_results.md)。本次只整理文档，没有运行新的性能实验。

## 1. 项目主线与版本含义

初始系统采用各向异性 KMeans 式分区、每维8-bit RaBitQ表示和cluster-centric GPU查询。后续工作分成四条线：加速构建；优化查询；补齐ANN/self-join/去重基线；通过消融检查性能与空间优势的来源。

算法来源与工程改造分别记录：各向异性损失及中心方程借鉴ScaNN/AVQ，RaBitQ编码与校正借鉴原算法；本项目实现GPU任务划分、批量中心统计与求解、缓存复用、共享内存布局、预取及融合筛选。官方ScaNN的KMeans分区和AVQ编码/可选AVQ分区路径需要分别对照，不能把本项目流程写成官方CPU流程的逐句移植。

**三个版本概念：**

- `Original/reference`：实验保留的对照实现，具体源码指纹随实验归档；“原版”不自动等于Git首个提交。
- **实验接纳配置**：在指定数据集、batch和历史预算上验证通过的backend/context/routing组合。
- **生产默认配置**：当前查询入口仍默认reference；已接纳优化需要显式选择。成功实验、代码存在、默认启用是三个不同状态。

## 2. 初始快照与统一评测（9月11–14日）

| 日期（2026） | 提交 | 改动 | 结果/影响 |
| --- | --- | --- | --- |
| 09-11 | [`481a3ab`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/481a3abc79f57b64d8e3b5e20cb5775bcc0b6eb2) / [`4ce61da`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/4ce61da48f639e01648af77a84bf2165baf8893c) | 纳入三个核心Python文件、基线、画图和V100结果；记录8卡V100与conda环境。 | 形成可追踪快照；初始IVF查询图属于这一时期的实现。 |
| 09-12 | [`2776018`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/27760182b6d6d5ef9758a9ed7a70d90a559ca9c5) / [`3b40c6c`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/3b40c6cbeaec5c922ac575692eecc4b323bf33cd) / [`cb16da8`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/cb16da82f1f483348b619327a0c0426003c8dc4b) | 从self-join试测转向独立query的ANNS比较；确认cosine精确GT、1M base、batch1000/10000、独立构建计时。 | 避免把自查询/度量差异造成的近1.0 Recall当作真实查询曲线。 |
| 09-14 | [`6873d63`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/6873d638bb5af3982a698ab7015c1e8dff4338ce) / [`ed30f17`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/ed30f179d5faee6e87e84d7a9f4e6d869b4a4f43) | 扩展LAION及512维V100支持，完成Ours/CAGRA/GGNN。 | LAION完整构建Ours约266s，暴露构建瓶颈。 |

证据：[V100/anns_confirmed](/home/lwx/V100/anns_confirmed)；[baseline/LAION_CONFIRMED.md](/home/lwx/baseline/LAION_CONFIRMED.md)；[V100/anns_confirmed/LAION/REPORT.md](/home/lwx/V100/anns_confirmed/LAION/REPORT.md)。

## 3. 构建优化：从逐簇执行到批量更新与复用

### 3.1 演进与接纳边界

| 阶段 | 提交 | 实现/分析 | 验证与决策 |
| --- | --- | --- | --- |
| 09-19 | [`9960e03`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/9960e0312d08233ff0c40e1ff39016134febf29a) | 制定不改损失、初始化、空簇与停止规则的优化计划。 | 先profile，再按分配/中心更新/量化拆解。 |
| 09-20 | [`49a9180`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/49a91809118e5000f9d4ccecd83174bf35d067eb) | 保留reference和兼容路径；分配采用矩阵乘法+融合loss/argmin；按簇大小分组、补齐后批量统计与求解。 | 9/19归档批量版完整构建SIFT9.457s、T2I15.370s、LAION42.392s。浮点次序改变可影响分配，不宣称全部逐位一致。 |
| 09-20–21 | [`9589e63`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/9589e630bb65d71bcd0f3ae0490db4ace432d24c) / [`22caf1b`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/22caf1bb3f62452cb30ed81bc0ea6feee991f348) | 增量维护中心统计，减少稳定阶段的重复计算。 | LAION百万规模继续缩短；查询回归与构建统计分开记录。 |
| 09-21–22 | 见本地结果及后续构建汇总提交 [`601f42e`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/601f42eed875b8eb452b111b3628226baac49c6c) | 加入完整损失缓存及融合量化候选评分的组合实验。 | 最终三次均值SIFT9.554s、T2I10.663s、LAION24.180s。此批目录/若干实现当前仍未纳入Git，不能指定一个已发布提交代表完整工作树。 |
| 11-26 | [`159b455`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/159b455b7c927ba771c6455615a36f8715a7ae91) | 用逐样本最优中心缓存+失效行重扫，尝试省去N×K损失缓存。 | LAION完整重算/完整缓存/新方案27.656/24.197/25.173s。新方案分配峰值降低，但完整缓存更快；未据此替换默认。 |
| 11-27 | [`9816d6e`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/9816d6e2333b1f51d1ce565722983516e40237d8) | 固定分配，比较逐样本原子、块内分簇、全局分组三种GPU中心汇总方式。 | 仅FP64向量和/计数/均值：10.058/10.385/3.921ms。此证据限于汇总组织，不等同完整各向异性更新或官方CPU/GPU速度比较。 |
| 11-27 | [`a31dc1f`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/a31dc1f2998e8e6e5e51b1f965fb74d7dcc4b404) / [`90c1d8e`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/90c1d8e140e8644d2797193d526707baf5de68f9) / [`3bd47fe`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/3bd47feafafd2b244c0672a4d7647d06ce5ccad1) | 修正官方ScaNN CPU路径、簇间并行与GPU映射的对应解释，梳理选用各向异性目标的依据。 | 区分任务目标、GPU实现创新和通用缓存；避免“CPU线程照搬为CUDA线程”成为未经实验支持的性能结论。 |

### 3.2 当前代码位置与复现注意事项

- `scann_indexing.py`：各向异性迭代与实现选项。
- `baseline/index_build_kernels/optimized.py`、`ops.cu`：优化分配、批量中心更新及CUDA入口。
- `baseline/index_build_kernels/cached.py`：增量统计、损失缓存等路径。
- `gemini_quantize.py`、`baseline/index_build_kernels/quantize.py`：量化reference与融合评分；量化贡献单独评估。
- `baseline/benchmark_index_build.py`、`benchmark_similarity_join.py`：完整构建与回归入口。

无缓存的融合argmin可边算边归约；完整损失缓存路径保存N×K损失以供复用。两条路径的空间与计算成本不同，不能同时宣称“保留完整损失缓存”和“不存损失矩阵”。

截至本次整理，以上部分核心文件有其他会话的未提交修改，`cached.py`/`quantize.py`及9/21–22结果目录仍为未跟踪文件。本次保留这些工作，不隐式提交。复现应使用各实验锁定源码、参数、数据SHA和归档快照；仅checkout某个提交未必恢复全部运行依赖。

- [baseline/INDEX_BUILD_OPTIMIZATION_PLAN.md](/home/lwx/baseline/INDEX_BUILD_OPTIMIZATION_PLAN.md)

- [baseline/INDEX_BUILD_IMPLEMENTATION.md](/home/lwx/baseline/INDEX_BUILD_IMPLEMENTATION.md)

- [V100/index_build_optimization/20260919/REPORT.md](/home/lwx/V100/index_build_optimization/20260919/REPORT.md)

- [V100/index_build_optimization/20260922](/home/lwx/V100/index_build_optimization/20260922)

- [V100/index_build_optimization/20261126_winner/REPORT.md](/home/lwx/V100/index_build_optimization/20261126_winner/REPORT.md)

- [V100/index_build_optimization/20261127_centroid_aggregation/REPORT.md](/home/lwx/V100/index_build_optimization/20261127_centroid_aggregation/REPORT.md)

## 4. 查询优化：13轮实验的实现与去留

固定同一索引与候选预算，预热2次+3×3计时，最终ID/分数/Recall逐点核对；诊断插桩单独运行。正式网格按用户确认逐步扩展，数据集独立进程串行。每个场景固定一个胜出配置重放全预算，未按每个top_c挑选不同backend拼接曲线。

“扫描”在这些记录中包括读取编码、矩阵评分、校正和局部top-10；选簇、动态任务准备、最终合并另列。扫描占比高是定位入口，后续通过内部周期、资源和消融进一步解释。

| 轮次 | 日期 | 提交 | 主要变化 | 结论 | 结果目录 |
| --- | --- | --- | --- | --- | --- |
| 起点 | 10-08 | [`7f12a9e`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/7f12a9ef3ed090218a0ebd258f68398133eb4af4) / [`45cea3f`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/45cea3fe29e72bd6a0ec8e0cc4c6479aff14da1a) | 分阶段profile，确认扫描及任务准备成本。 | 确定先改任务粒度与扫描实现。 | [20261008](/home/lwx/V100/query_optimization/20261008) |
| 1 | 10-09 | [`53e60f2`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/53e60f2ff1614843b31f9d16117a81b7f13b644e) | 将一个簇内串行query批次拆成独立GPU任务，增加D128分块选项。 | LAION验证后保留原版作reference。 | [20261008_scan](/home/lwx/V100/query_optimization/20261008_scan) |
| 2 | 10-10 | [`00a2d61`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/00a2d61bed814438d889448d5a65bd36cb2b3b13) / [`7e7f85d`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/7e7f85d4cacef143e393cefcd6efe739e9830728) | q16/q32/q64任务粒度与显式静态context。 | LAION/SIFT按场景选择；SIFT小batch最初候选高预算回退，整条曲线改用通过回归的版本。 | [20261009_tiles](/home/lwx/V100/query_optimization/20261009_tiles) |
| 3 | 10-10 | [`5eae988`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/5eae9883c2ae79f3f49accbe2416679e723a221d) / [`5bda97b`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/5bda97bb27efa243a0a370d2af9713c1d9fb572b) | 固定展开top-10插入，uint8/half打包装载。 | 相对第2轮，LAION小/大batch中位+57.9%/+20.5%，SIFT+42.1%/+47.2%。 | [20261010_selection](/home/lwx/V100/query_optimization/20261010_selection) |
| 4 | 10-10 | [`1a7c7e8`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/1a7c7e8b8986e5216873258b9b8034e6362e62a3) / [`31e6ffc`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/31e6ffc1ddd8e62f56f494fc87d57f7eef3ae63d) | query共享内存复用、协作评分。 | 全部候选未接纳：增加共享内存/同步可能抵消复用；负结果保留。 | [20261010_reuse](/home/lwx/V100/query_optimization/20261010_reuse) |
| 5 | 10-10 | [`d9a4010`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/d9a4010e5b56af8f9cda3a3dfdca70a502015ac0) / [`0fc15db`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/0fc15dbb6065d61f39f77517ec5bc4b6b567ecc9) | warp内评分/top-10，以及D256。 | 仅LAION大batch warp路径接纳，中位+1.71%；D256及其他场景未通过。 | [20261010_warp](/home/lwx/V100/query_optimization/20261010_warp) |
| 再profile | 10-11 | [`c14c7a5`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/c14c7a57a04ade743d828377bdc28fd0b1730966) | 检查已接纳路径的内部耗时、共享内存与资源。 | 优先调整16维WMMA块布局。 | [20261011_reprofile](/home/lwx/V100/query_optimization/20261011_reprofile) |
| 6 | 10-11 | [`9f07f80`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/9f07f803c799e03359b7687aca2d3c6ca403e45a) / [`24b68b6`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/24b68b6b264922858703e15c343928edca2b908f) | 16维块优先共享布局，复用候选scratch存放结果。 | LAION大batch接纳v6 q32 alias。 | [20261011_layout](/home/lwx/V100/query_optimization/20261011_layout) |
| 7 | 10-11 | [`b6545ce`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/b6545ce9111c626b3244f778016db4dfecee74bc) | 将v6迁移到LAION小batch及SIFT。 | SIFT小/大相对v3中位+45.48%/+71.98%；LAION小batch14个回退点，保留v3。 | [20261011_transfer](/home/lwx/V100/query_optimization/20261011_transfer) |
| 8 | 10-11 | [`cdeaa05`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/cdeaa05c7dd65dd4486b289a31c5ac7e37b6dd48) | 补测T2I两batch。 | v6 q32 alias无context全预算通过，相对Original中位2.207×/2.721×。 | [20261011_t2i](/home/lwx/V100/query_optimization/20261011_t2i) |
| 再profile | 10-11 | [`5c1008d`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/5c1008da284f3ae5f56d50b805470af34b128e86) | 分析LAION现有路径及小预算回退。 | 优先预取候选tile。 | [20261011_layout_reprofile](/home/lwx/V100/query_optimization/20261011_layout_reprofile) |
| 9 | 10-11 | [`06368bc`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/06368bc0f9e308f536d9e8d4ba7c6739d548819b) | D512寄存器预取，专用展开。 | LAION大batch v7全44预算通过，相对v6中位+44.99%；包含多项改动，未独立归因于预取。 | [20261011_prefetch](/home/lwx/V100/query_optimization/20261011_prefetch) |
| 10 | 10-11 | [`1f0e88a`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/1f0e88a0e719cdf7cc6f0cd2f3c9e96deb140cac) | LAION小batch迁移v7；新增SIFT D128预取v8。 | LAION小batch相对v3中位+62.11%；SIFT小/大相对前版+5.28%/+11.18%。 | [20261011_prefetch_transfer](/home/lwx/V100/query_optimization/20261011_prefetch_transfer) |
| 再profile | 10-11 | [`1904440`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/19044405c58c6ccc8c9247893c251470d9b8edc2) | 检查SIFT小batch资源与任务粒度。 | 尝试将128线程降为64线程。 | [20261011_sift_reprofile](/home/lwx/V100/query_optimization/20261011_sift_reprofile) |
| 11 | 10-11 | [`b69e986`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/b69e9860edcb0459f1fbbf66b06506373adb1575) | D128/q32两warp、64线程v9。 | SIFT小batch全25预算通过，中位+7.12%；诊断计数曾修正，使用修正后完整重测。 | [20261011_sift_twowarp](/home/lwx/V100/query_optimization/20261011_sift_twowarp) |
| 12 | 10-11 | [`0de5f69`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/0de5f69d79fb6cd2955634fec95e8619dec25b0f) | GPU计数→前缀和→分发替代原任务整理，保留扫描kernel。 | SIFT小batch中位+19.73%；包括每次动态分配。 | [20261011_sift_routing](/home/lwx/V100/query_optimization/20261011_sift_routing) |
| 13 | 10-11 | [`d1fa9ed`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/d1fa9ed0f53b520942b97adfaa059347e78ba41d) / [`eb8a870`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/eb8a8700545ecb33edede294c8b40b2b42cabbfe) / [`4e1511c`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/4e1511c235feba289d26579c1654c34c8c31715d) | histogram任务准备迁移到其他五场景。 | 全预算通过；SIFT大+4.73%，LAION小/大+4.41%/+1.23%，T2I+7.08%/+2.26%。 | [20261011_routing_transfer](/home/lwx/V100/query_optimization/20261011_routing_transfer) |

### 4.1 当前已接纳配置

通过 `RABITQ_QUERY_BACKEND` 显式指定扫描，所有下列场景另设 `RABITQ_QUERY_ROUTING=histogram`。context按表准备并传入，准备成本归入构建/加载，修改索引后需重建。

| 数据集 | batch | 扫描backend | context | 最终全预算QPS比Original的中位数 |
|---|---:|---|---|---:|
| SIFT | 1000 | `scan_v9_q32_t64` | 是 | 3.348× |
| SIFT | 10000 | `scan_v8_q64_prefetch` | 是 | 3.877× |
| T2I | 1000 | `scan_v6_q32_alias` | 否 | 2.434× |
| T2I | 10000 | `scan_v6_q32_alias` | 否 | 2.756× |
| LAION | 1000 | `scan_v7_q32_prefetch` | 是 | 4.141× |
| LAION | 10000 | `scan_v7_q32_prefetch` | 否 | 3.915× |

以上为配对QPS比值的中位数，各阶段增益存在交互，不能直接相加。SIFT小batch来自第12轮，其余来自第13轮。与CAGRA的对比复用归档baseline，结论按实际Recall门槛和场景报告。

源码与使用说明：[integration_copy.py](/home/lwx/integration_copy.py)；[baseline/query_kernels/README.md](/home/lwx/baseline/query_kernels/README.md)；[baseline/query_kernels/optimized.py](/home/lwx/baseline/query_kernels/optimized.py)。原版入口与早期CUDA文件保留；最新实现包括`layout_v6.cu`、`prefetch_v7.cu`、`prefetch_v8.cu`、`twowarp_v9.cu`及routing代码，实际名称以目录为准。

## 5. Baseline拓展与任务口径演进

### 5.1 ANNS、跨集合join、self-join

| 时期 | 提交 | 变化 | 口径/限制 |
| --- | --- | --- | --- |
| 09-24 | [`cf2e33d`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/cf2e33dd07424c1aec0cd9b23646e3274234f240) / [`9efb3f2`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/9efb3f28d7c26699a23e7dbb4ff52b399440a4eb) | GANNS NSW接入与三数据集百万测量。 | GPU常驻查询，独立query/cosine。 |
| 09-25–28 | [`a3f7b3f`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/a3f7b3fd0ae6bbe1a9a51877987bd97fc5acff07) / [`3876a3e`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/3876a3eca78cf6f7a75ec7349f12525d56954aeb) / [`ba6217a`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/ba6217a54d07a6ef8f9d1121a35f235be4380a03) / [`c4afa05`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/c4afa05161b653641f14c2f1aed5826c92fdeadb) / [`64d357f`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/64d357f44c7dda1bcb9d44765389e2f4f192ed53) / [`079ae2a`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/079ae2a6e81970ee7715be7bf41ae45fe616f0d0) / [`02f47aa`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/02f47aae3018763664477c5f3cf93e651611ddc0) | BANG接入；修复候选容量；持久化DiskANN图/PQ；补齐两batch全曲线；LAION升级PQ256。 | 每条曲线来自同一索引；max(L+120,2L)容量及高质量索引影响单列。 |
| 09-28 | [`65f1944`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/65f1944db049d35e45d13cdf375189924933b8bf) / [`04d71a7`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/04d71a7dd9aa557b1d669280bb2815479c9df4f4) / [`f45046c`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/f45046c1cd8b72ab43325ff9e7264a70afd1b1b4) | 扩展GANNS搜索/构建参数；形成五方法论文风格图。 | 保留低QPS和Recall未达目标的点；不按曲线趋势生成未测性能。 |
| 10-29–30 | [`6d09b5b`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/6d09b5b36925a2371b33034427cbad216d1829df) / [`3bf9e3a`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/3bf9e3ada71cbf3c9d336964993428c468b6e04c) / [`d9251e3`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/d9251e36d240904067bb5fb35607e761b9888516) | Hitcher论文Zenodo代码接入与输出补齐；由首轮T2I转为三数据集nlist=2000。 | Hitcher/Ours采用主存query到主存邻居计时；3次中位数，区别于GPU常驻主图。 |
| 10-31 | [`a136d1e`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/a136d1e57b898100d86ed5e2a85c1afb4bd08e1b) | Jasper V100接入，三数据集84查询点及9次构建完成。 | GPU常驻六方法图；4-bit量化+FP16精排，LAION .98/.99未覆盖。 |
| 10-31 | [`a4292d1`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/a4292d1e8720dba5422bede3b621ac2a7a4d6599) / [`398fdef`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/398fdef26ae2cd8e71d2f7b1aca9828d69d9c13c) / [`7798fa0`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/7798fa04a74845d36ff65e5048e77f86dc9cc26f) / [`086a5de`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/086a5de9fdaf564cdd75419e0de45b2631b14c14) / [`8117e0e`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/8117e0e447ec6272806343a75cc661a2d48375a8) | cuVS NN-Descent/Tagore及Ours原始L2 self-join接入；从单次接入转为参数扫描与3次重复。 | SIFT1M完整N×10输出；90次任务，按用户要求分三卡执行。构图+整理与Ours构建+全库查询比较。 |
| 11-18–19 | [`df8f1f6`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/df8f1f693d9d730ef5ea815b54a897de5e52ea11) / [`3e249d6`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/3e249d67600051d28d975c2c41b6aac8370bf1e0) / [`601f42e`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/601f42eed875b8eb452b111b3628226baac49c6c) | 增加IVF-Flat/PQ/RaBitQ、ScaNN CPU、SemHash、NeMo准备时间。 | 54次fresh构建完成；native API与host-ready分开，无等Recall构建结论。 |

当前总计划：[V100/similarity_join_analysis/Similarity_Join_Evaluation_Plan.md](/home/lwx/V100/similarity_join_analysis/Similarity_Join_Evaluation_Plan.md)。ANN导航图的邻接表不直接当作kNN self-join输出；这促成10月底引入直接近邻图构建baseline。

### 5.2 语义去重：从初步参考到固定历史库实测

目录名含`incremental`的实验不自动具有持续插入语义。最新主图固定历史S、独立Q、只判断Q是否在S有阈值邻居；Q不插入S、Q内部重复不删除。重复检测GT为embedding精确阈值判定，不能称为人工语义真值。

| 时期 | 提交 | 演进 | 关键限定 |
| --- | --- | --- | --- |
| 09-15 | [`e921cd5`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/e921cd59f2a27d31403f5aebe4939f6ad1d9eded) / [`fe31ec2`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/fe31ec24c2528dc5ae2761e590dbc1ce3b6cdc03) / [`b54589a`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/b54589a8f6cfc9323ce661545dc68056d9d3ee49) | 缓存聚类后的共同规则参考评测。 | 这一步尚未构成完整官方NeMo对比。 |
| 09-30–10-02 | [`2901be7`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/2901be7e6c8bd486f462b1d74b773ebea32618f2) / [`a4e0a7a`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/a4e0a7a0b20a20f4d020302d891b6a80f27dc8e4) | 三数据集静态跨集合NeMo/Ours验证；澄清SemDeDup簇内候选与全库阈值GT的关系。 | 旧跨模态LAION在高阈值无正例；不能据此判定重复检测优秀。 |
| 10-22–24 | [`1c01744`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/1c0174436141be18872088ad43cceb56307b1372) / [`15ecc96`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/15ecc964680259e6185bc8d967dfe064c14acee0) / [`3e23f53`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/3e23f53b5e6bb0133a594dbce4cf8158be1a94c1) / [`7f1e2e7`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/7f1e2e7674d315081738ac308eda01c7547c5349) / [`93da1fb`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/93da1fbfea8cc6f454c88c775deff71a20be7242) | 校准、固定历史库适配、后台恢复，补原始Q及SIFT10K。 | 初始准备与每批时间分离；保存删除标记、GT、阈值和精度门槛。 |
| 10-24–27 | [`6201e57`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/6201e579953bb26ccf43f09f7417c60759d20221) / [`59ce53f`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/59ce53fe9acf2283fcba6d19b3ebd10afa3d6f60) | 单簇覆盖诊断，比较L2/spherical聚类。 | 用于解释候选漏搜；不等同主流程质量提升。 |
| 11-11 | [`f3e4bc6`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/f3e4bc62b45874dfbb50263586b131b5ef2dcf61) / [`4cbceba`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/4cbceba9efde398be6983c2e0c319e2dd15e1c6c) / [`5fb6463`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/5fb64632fdcc94f0b7df7d4a3ab2d62e6dc1f0bb) / [`32e807c`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/32e807c8f760af6e9b6ddc9c0382717402239b59) / [`7f494cb`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/7f494cbffa47d8239d962f3c04b35db63f34c173) | 接入SemHash/SemDeDup；缓存历史S；调整SemHash M；skip exact与低K消融。 | 固定图比较保留；SemDeDup极小K有显存预检跳过。 |
| 11-12 | [`75c60f2`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/75c60f23b39ace8e2d1f6004db9a21b71b0b2243) / [`e3d0277`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/e3d027750a560e6db8e881e28be001cbae6fa28f) | LAION改用image→image，S900K/Q10K独立划分，τ=.85/.90。 | 与ANNS text→image/1M协议分开。 |
| 11-12–14 | [`3fca157`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/3fca157e295ab8d4a8a3340b6ac06888b8a561f2) / [`1a2fda9`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/1a2fda9fdd708cd6032ffe21ee2a0a88b54bda69) / [`d1dc9d6`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/d1dc9d604a024a02d70197bc13ecf1824ca80688) / [`3321bec`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/3321bec2b529b6ced2366661ce025328e576821a) / [`10a2481`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/10a2481725b99a05f69e84f4cb3ce594da85f93c) | NeMo固定历史缓存适配，修复路由并完成SIFT/LAION。 | 仍采用官方pairwise核；部分S-S/Q-Q计算保留。不能描述为NeMo原生动态插入接口。 |
| 11-14 | [`e8e0b89`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/e8e0b8939bf377946baf692f8114aa6c86ceee84) / [`a725da9`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/a725da97a3ab5027eb8799338a591286cc092ae9) / [`25ec006`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/25ec006f0206acbc8d1b2c3af30adb35188ec8e1) | 制作SemHash多M实测前沿及固定M4三方法图。 | 当前截图使用M4版；审计无生成点，每种曲线保留原始来源。 |
| 11-16 | [`f3ce886`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/f3ce88677b0db97d4e6ef863e021c1cb50a07e6b) / [`09fce99`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/09fce99c8a8bc4a6a1cf6471631718e6ea3b50c3) / [`a35be77`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/a35be7712877e9a34e4b702401e28c61d185bc29) / [`e597ef2`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/e597ef24e96d07988220d2e2d35d59592d3f06f6) | 拆解SemHash CPU候选搜索/验证和NeMo pairwise/等待等成本。 | 诊断不替代正式计时，不把异步/嵌套阶段简单相加。 |

**旧展示材料的使用边界：** 10月27日部分周报图包含明确标注的10K投影；11月12日也存在展示用增补点版本。这些文件可用于追踪讨论过程，不能作为论文实测结果。当前选择11月14日`three_methods_m4_v1`的测量与审计，相关图表路径及数值见实验结果第7节。

当前三方法主图目录：[V100/semantic_dedup_incremental/20261114_three_methods_m4_v1](/home/lwx/V100/semantic_dedup_incremental/20261114_three_methods_m4_v1)；四方法与其他M的结果仍保留在各自归档目录。

## 6. 优势验证：把实现说明转成可检查的实测证据

这一阶段保持当前实现，逐项检验“大batch为什么快、哪些设计有效、是否省显存”。具体数据见实验结果第8节。

| 日期 | 提交 | 实验 | 证据/边界 |
| --- | --- | --- | --- |
| 10-23 | [`20b6f76`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/20b6f7688cf9a7292ddf4bc06ea7e51bb4ffb579) | 阶段拆解及相同10K查询一次执行/分10批。 | T2I快2.262×、SIFT1.895×；隔离query集合与预算差异。 |
| 10-23 | [`af43353`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/af433532fbb64b964dce1eaf37869e051e94a39f) | 融合top-10与写全分数后独立选择。 | T2I小/大batch完整查询1.135×/1.349×，结果一致。 |
| 10-23 | [`8eb3890`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/8eb38909bd76e25bcd2c77e74999596cb7df0e4d) / [`8f16f13`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/8f16f139e0a1470472005f0468b14b8b4668a43b) | 32query共享与2×16分别加载；额外控制共享内存容量。 | 同容量吞吐1.086×/1.105×；逻辑加载字节不当作DRAM实测流量。 |
| 10-23、27 | [`521bfb2`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/521bfb2582bcfe6338e36c04996ba72466a88477) / [`3166e07`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/3166e0792b3e1e4d11c934a183b460dbc38ff25d) / [`be6f848`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/be6f84808727c2a8e1b0226b09a3dc4e996eb605) | Ours/CAGRA存储、查询与构建峰值。 | 常驻索引约减少70%–76%；构建峰值更高，保留这一代价。 |

## 7. 量化方向：11月24日的新证据改变了贡献定位

导师提出“已有cuVS GPU量化，为何自行tensor化”，因此补充原PyTorch、融合CUDA、cuVS逐向量t与公共t的对照。随后验证不量化和替换量化器，避免把压缩收益直接等同查询加速。

| 提交 | 变化 | 结论 |
| --- | --- | --- |
| [`731c780`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/731c780ef32963ffb1e15dc247c29ff16ca10c8c) / [`af9f4e4`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/af9f4e4edc72e547c969e17f87186d0ba930bf49) | T2I/SIFT四量化器，各3次fresh量化。 | 融合相对原PyTorch快5.18×/3.17×；cuVS逐向量仍比融合快2.31×/2.64×。公共t误差更大；随机对RMSE不是ANN Recall。 |
| [`4b54740`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/4b5474072696f572482ebc82558cb6cf9485ad1f) / [`975c137`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/975c137e5a1cd448a05996cccff56d26619117c5) | ScaNN+FP16与ScaNN+RaBitQ同扫描框架消融，200点。 | FP16在已测SIFT/T2I达到.95的查询更快；量化常驻存储少44.8%/47.6%。改图例明确两种链路。 |
| [`83a8aa6`](https://github.com/WENxinlai/ScaNN_RabitQ_Server/commit/83a8aa6c5168932849b47fb30f24cd6d4ea4837b) | 把cuVS量化编码适配到我们的kernel，四链路400点、24次准备。 | cuVS逐向量准备快，查询代表点与TCR差距不足1%，仍未超过FP16；当前默认未切换。 |

适配过程保留各量化器的原生旋转/搜索策略；只调用cuVS编码并解包成我们需要的布局，不调用它的LUT16查询。结果支持“可替换编码器缩短准备”与“压缩节省存储”，尚不支持“自研量化速度优于cuVS”或“量化在已测场景加速查询”。独立归因需固定旋转、候选t与精度。

- [baseline/rabitq_comparison](/home/lwx/baseline/rabitq_comparison)

- [baseline/query_quantization_ablation](/home/lwx/baseline/query_quantization_ablation)

- [baseline/rabitq_encoder_transfer](/home/lwx/baseline/rabitq_encoder_transfer)

- [V100/rabitq_comparison/20261124_encoder_transfer_v1/FINDINGS.md](/home/lwx/V100/rabitq_comparison/20261124_encoder_transfer_v1/FINDINGS.md)

## 8. 当前项目状态与后续记录规则

**完成并可引用：** 三数据集已接纳的查询优化；六方法ANNS图；Hitcher等nlist主存到主存对比；SIFT self-join正式网格；SIFT/LAION固定历史阈值去重；三数据集构建/存储汇总；T2I共享与融合消融；SIFT/T2I量化及FP16消融。

**仍需补证：** 最新版IVF原生查询同口径比较；各向异性分区相对普通/球面KMeans的质量–成本权衡；Tensor Core独立贡献；高Recall候选覆盖与量化排序损失；T2I/LAION self-join；新协议T2I去重、pair recall/真正动态插入/下游任务；LAION量化消融与受限显存规模扩展。具体优先级与缺口见实验结果末节，本清单不自动授权新性能网格。

**复现与维护：**

1. 每个新实验先锁定输入、指标、计时边界、参数网格和代码指纹，确认后再运行。
2. 把实现提交、实验完成提交、接纳决定分别记录。后台启动或编译通过不算完成评测。
3. 每条主图曲线保留原始点及来源；新协议另建目录，保留旧结果。失败、回退、资源限制也记录。
4. 本次未提交其他会话的核心代码和结果。工作区与已发布Git版本的差异，需要在正式论文复现包发布前专门清理和锁定。
5. Git查阅：`git log --date=short --oneline`查看概要；`git show <commit> --stat`定位变化；`git show <commit>:<path>`读取提交时文件。当前目录文件可能更新于该提交之后。

## 9. 论文准备：技能安装与文献笔记（2026-11-28）

- 安装用户指定的学术研究套件（5项）及反防御性写作中英文技能（2项），固定来源提交并补齐共享资源；检查入口文件与上游Git blob一致。[安装记录](skills_installation.md)。
- 为现有11篇论文PDF和2项软件资料建立13份结构化笔记，逐篇记录动机、方法、实验、来源定位和阅读范围。[阅读索引](related_papers/README.md)。
- 核对代表性实验数字与版本信息；区分预印本与正式年份、训练数据效率与检索指标、原向量精排与多bit估距、在线尾延迟与批查询吞吐。笔记中的数字归属于各篇原论文，未复跑。
- 新增资料指纹及来源清单 `related_papers/SOURCES.json`；Git仅纳入新文档与清单，不上传论文原件、数据或本机技能目录。`paper_plan.md`仍为空，实验记录及核心实现未改变，也未启动新性能评测。


## 10. 论文独立分支（2026-11-29）

从`main`的`fb78f6e`创建`paper-writing`，论文材料在既有仓库内独立迭代。新增目录README及提交说明，跟踪现有记忆快照、论文计划和VLDB写作源文件。既有未提交代码继续保留在工作区，本次未纳入；切换分支不会自动隔离这些修改。分支操作及文件入口见[README.md](README.md)。


## 11. 独立worktree与ScaNN-GPU Method初稿（2026-11-29）

- **工作目录分离：** 按用户确认的替代路径，将`paper-writing`放入`/home/lwx/.worktrees/paper-writing`，原`/home/lwx`回到`main`。分离前论文目录无新增未提交改动；146个原目录修改/未跟踪文件及42个论文文件经指纹/复制核验保留，备份见README。未强制切换、丢弃改动或提交无关代码。
- **正文：** 沿VLDB样式撰写约950词英文Method，拆成设计概览、各向异性分区、GPU融合与批量化、迭代复用四个`.tex`。明确目标与变量、初始化/分配/更新/终止、CUDA分配与PyTorch批量求解、统计更新与可选完整损失缓存；原模板入口另存`template_example.tex`。
- **叙事与依据：** 以SemDeDup支持聚类路线，以ScaNN AVQ支持高内积误差动机；不给出尚未验证的候选覆盖收益。区分流式融合和缓存分配，中心更新用线性系统而非显式求逆。源码依据、具体参数、单位范数简化与计算范数的关系记录在`METHOD_NOTES.md`。
- **验证：** latexmk/BibTeX编译成功，2页预览无未定义引用或溢出警告；可视检查两页；损失展开、正则中心梯度与迁移统计的CPU float64核对通过；正文缩写检查及人工核对完成。官方样式不变。
- **范围：** 本次只改论文和工作区说明，不搬运原目录未提交实现，不重跑性能实验，不更改现有实验数据。全文计划和后续方法模块暂留待后续讨论。


## 12. Method源文件合并（2026-11-29）

按用户要求将四个子节的完整正文按原顺序合并到`Official_VLDB_Template/gpu_scann_method.tex`，删除`sections/`中的四个拆分文件。保留文件内小节标题、原公式及引用；同步工作区说明和编辑入口。

验证：完整正文token序列与合并前一致；latexmk编译成功，PDF提取文本逐字节一致，仍为2页。


## 13. 用户新版概览修订（2026-11-30）

基于用户最新未提交稿，将paragraph格式改为段首粗体，按要求修改4.1.1的查询阶段、ScaNN/Google CPU实现与GPU设计动机，清除TODO及占位图。补充Faiss与官方源码引用、修复ScaNN键及算法环境依赖。latexmk生成3页、引用与交叉引用通过，核对首节格式；保持其他技术内容。


## 14. E-means精读与代码下载（2026-12-02）

根据用户提供的v1论文新增[详细笔记](related_papers/notes/16_Emeans.md)，重点讲解EMA更新、调度、复活、finalization、scaling laws及GPU/IVF机制，逐表记录原文结果并区分v2。官方Faiss源码归档已下载，标明快照、MIT许可和与v1的实现差异。校验PDF副本SHA、归档文件一致性、链接及来源清单；不安装、不跑性能实验、不提交原论文及第三方代码。
