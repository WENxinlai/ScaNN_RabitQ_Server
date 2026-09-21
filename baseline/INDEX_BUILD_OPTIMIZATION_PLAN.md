# 各向异性 IVF 建索引 GPU 优化计划

日期：2026-09-20。状态：**第一阶段实现和 LAION/SIFT/T2I 回归评测已完成；批量更新后端仍作为实验路径保留，待等召回曲线验收后决定默认切换。**

本阶段目标：保持当前各向异性聚类与 RaBitQ 的算法逻辑，降低完整索引构建时间，争取在相同单卡 V100、相同数据规模下快于 CAGRA 和 GGNN。优先处理 LAION 1M，再回归 SIFT/T2I。

建议路线：**缓存不变量 → 分块 GEMM 与损失/argmin 融合 → 簇统计和中心求解批量化 → 完整索引与查询质量回归。** GPU 矩阵乘法优先使用成熟库，自定义 CUDA 负责融合、分组、归约和调度。第一阶段已经按此路线落地并完成三数据集回归；批量更新路径的查询质量仍需按等召回曲线验收。

## 1. 已有结果与需要达到的速度

### 1.1 事实依据

读取了 [项目记忆](../PROJECT_MEMORY.md)、[LAION 报告](../V100/anns_confirmed/LAION/REPORT.md)、[原始 Ours JSON](../V100/anns_confirmed/LAION/run_20260914_recovery/ours.json) 和相邻日志。用户提到的 [BUILD_TIME.png](../V100/anns_confirmed/LAION/BUILD_TIME.png) 对应以下构建结果。

| LAION 1M × 512，单卡 V100-SXM2-32GB | 三次构建均值 | 样本标准差 |
|---|---:|---:|
| Ours 完整索引 | 266.027 s | 2.185 s |
| cuVS CAGRA | 24.936 s | 0.678 s |
| GGNN | 98.838 s | 0.062 s |

Ours 分阶段均值：聚类 **260.873 s**、量化 **5.131 s**、重排 **0.022 s**；聚类约占 **98.1%**。这些是历史实测。Python 循环、同步、GEMM、求解分别占多少时间，尚无分算子 profile，后文按代码结构列出的瓶颈属于待验证判断。

计划初稿所读取的原版 [scann_indexing.py](../scann_indexing.py) SHA-256（后续实现已修改文件）：

```text
50c563a7c9577593da6dc24827db9e4ec532b44c23ca9050fd5d043fae3cc096
```

该 hash 与 LAION 原始 JSON 记录一致，可用对应历史版本解释该次测量。构建参数为 `K=2000, max_iters=100, T=0.1, seed=100`；RaBitQ 为每维 8 bit、floor、128 个 t 候选。日志没有提前收敛输出；结合原循环可判断该次运行走完了 100 轮，下一轮会显式记录实际轮数。

计时边界来自 [OursBackend.build](benchmark_similarity_join.py) 和 [LAION runner](benchmark_laion.py)：归一化 FP32 数据已在 GPU 后开始，到量化编码、中心及原始 ID 重排完成为止，阶段边界同步 GPU；不含文件读取、初始 H2D、GT、模块导入/JIT。优化后的新预计算和工作区准备必须留在对应构建计时内。

### 1.2 目标预算

若量化与重排维持约 5.153 s：

| 目标 | 完整构建要求 | 聚类预算 | 聚类相对当前的必要加速 |
|---|---:|---:|---:|
| 超过历史 GGNN | < 98.838 s | < 93.685 s | > 2.78× |
| 同时超过历史 CAGRA/GGNN | < 24.936 s | < 19.783 s | > 13.19× |

因此，省掉几秒分配时间不足以完成最终目标，需要同时降低 assignment 和中心更新成本。历史数值作为工程预算；最终“超过”应在同一环境复测三种方法后判断，接近的差异需要考虑计时波动。

其他数据集的历史最强构建对手不同：SIFT 为 GGNN 约 13.91 s，T2I 为 CAGRA 约 26.30 s，不能把 LAION 的 24.936 s 当作三个数据集共同验收线。对应原始汇总见 [SIFT/T2I 报告](../V100/anns_confirmed/REPORT.md)。

## 2. 必须保留的算法与实现契约

### 2.1 Assignment 的数学表达式

对样本 `x_i` 和中心 `c_j`，定义：

```text
s_i   = ||x_i||²
t_j   = ||c_j||²
z_ij  = x_i · c_j
p_ij  = (s_i - z_ij)² / max(s_i, 1e-8)
L_ij  = eta_i * p_ij + (s_i + t_j - 2*z_ij - p_ij)
label_i = argmin_j L_ij
```

优化版本仍对全部 K 个中心求最小各向异性损失。输出是 N 个标签与 N 个最小损失，不需要保存完整 N×K 矩阵。数学上可以合并 `eta*p-p`，首版融合 kernel 应先保留原运算顺序，并控制 FMA contraction；公式相同不意味着 FP32 每位相同。

### 2.2 中心更新的数学表达式

以当前代码为准，更新阶段使用共同标量 `eta = eta_tensor[0]`。令 `r_i=||x_i||`，对于簇 j：

```text
a_i = r_i ** ((eta - 3)/2)
b_i = r_i ** (eta - 1)
Y_j 的每一行 = a_i * x_i，i 属于簇 j
s_j = Σ b_i
v_j = Σ b_i * x_i
G_j = Y_jᵀ Y_j
A_j = s_j I + (eta - 1) G_j + 1e-8 I
c_j(new) = eta * solve(A_j, v_j)
```

保留原代码对 `r_i < 1e-20` 的权重覆盖、Cholesky 优先和通用线性求解回退。可以并行构造与求解不同簇的系统，不能把它简化为簇内均值。这里的 `s_j` 是权重和，与上一节的样本平方范数 `s_i` 含义不同。

### 2.3 容易在优化中意外改变的行为

| 项目 | 原行为与约束 |
|---|---|
| 初始化 | CPU `torch.randperm(n)[:K]`，seed=100。保留初始化 ID 和 RNG 消耗；换成 GPU randperm 通常会换初始中心。 |
| 数据与 eta | 数据虽已归一化，FP32 范数仍有误差；assignment 用逐行 eta，更新用第 0 行 eta。保留这个差异，不把范数强制写成 1，也不顺手修正更新公式。 |
| 并列最小值 | 原局部 min 取首个 ID，跨中心块用严格 `<`；相同有限损失应选最小全局中心 ID。 |
| 空簇 | 保留旧中心，不能重新采样或清零。 |
| 正则与求解 | 保持 `1e-8`，先 Cholesky、失败再通用 solve；不自动增大正则或改成近似 CG。 |
| 迭代方式 | 全部 assignment 使用本轮旧中心，全部更新结束后才进入下一轮。禁止边处理样本边更新中心。 |
| 停止规则 | 保留 Frobenius 范数 `norm(C_new-C_old, 'fro') < 1e-5` 和最多 100 轮。 |
| 最终返回 | 原函数返回更新后的中心，以及该次更新之前计算的标签/最小损失。首版保持这一时序，不额外追加最终 assignment。 |
| 输出接口 | 兼容 `centers, assignments, inverted_index, losses`；保留标签、原始 ID、dtype/device 及索引成员关系。 |
| 量化/搜索 | 保留旋转矩阵生成方式、8-bit、floor、128 个候选及现有搜索计算。 |

“算法等价”按实数数学运算及上述离散规则定义。批量 GEMM、归约、求解可能改变 FP32 舍入，并进而影响边界样本的标签和后续聚类轨迹；不能承诺最终索引逐位一致。实施时分别报告数学契约、数值误差、标签变化、迭代轨迹和查询质量，不能仅凭 Recall 接近就宣称实现等价。

## 3. 参考实现具体提供了什么

### 3.1 cuVS：GPU 组织方式可借鉴，训练算法需区分

核对了官方 [IVF-Flat build 源码](https://github.com/NVIDIA/cuVS/blob/main/cpp/src/neighbors/ivf_flat/ivf_flat_build.cuh)：其 `build` 根据训练集比例选取训练行，调用 balanced k-means，再加入数据；stream 和工作区贯穿构建流程。可借鉴显存复用与 GPU 数据组织。直接调用这个 `fit` 会换掉当前训练集合/聚类逻辑，不属于本计划的等价替换。

本地进一步阅读 `/home/lwx/cuvs_rabitq/`，HEAD 为 `52793fc83b61d52e44922b45d0e7a764ca24c657`：

| 参考文件/位置 | 实际机制 | 对本项目的用途 |
|---|---|---|
| `cpp/src/cluster/detail/kmeans.cuh`，`update_centroids`，约 278 行 | `reduce_rows_by_key` 聚合样本，按 key 汇总权重，再更新中心 | 借鉴按标签归约，计算我们的 `s_j/v_j`；额外的 `G_j` 和 solve 仍需实现。 |
| `cpp/src/cluster/detail/kmeans_balanced.cuh`，`calc_minibatch_size`，约 226 行 | L2 fused nearest-neighbor 路径只需每行 key/value 等工作区；其他路径考虑距离块存储 | 为各向异性损失设计专门的“计算＋argmin”，按工作区预算分块。L2 专用距离公式不能直接复用。 |
| `cpp/src/neighbors/ivf_flat/ivf_flat_build.cuh`，约 406 行 | 抽取训练行、balanced fit、extend | 学习 stream/工作区/倒排表构造；保留我们的全量训练与平坦分区。 |
| `cpp/src/neighbors/ivf_pq/ivf_pq_build.cuh`，约 1266–1330 行 | 训练采样、balanced hierarchical k-means 的调用路径 | 说明官方 IVF 训练成本包含不同算法选择，不能把其速度直接当作我们损失函数的性能上限。 |

本地 `kmeans_balanced.cuh` 和 `ivf_pq_build.cuh` 有已有未提交修改，本文引用的是读取到的本地工作树；上述 HEAD 不能单独代表这两份文件。官方 main/master 链接是本次调研入口，落地复用时需固定源码 commit、检查许可证与 sm_70/当前 CUDA 兼容性，不引入整棵 cuVS 依赖作为默认前提。

### 3.2 Google ScaNN：尽早归约，避免保留无用距离

官方 [gmm_utils.cc](https://github.com/google-research/google-research/blob/master/scann/scann/utils/gmm_utils.cc) 的 `UnbalancedFloat32PartitionAssignment` 调用 `DenseDistanceManyToManyTop1`，按数据块写回 top-1。`SinglePassUnbalancedFloat32PartitionAssignmentAndAggregate` 将块内结果按簇分组，局部累加后合并。这里是 CPU C++/线程池实现，可借鉴“计算后立即归约”和“先局部聚合”的组织方式，GPU 版本需要重新实现。

本次不把官方这条 GMM 分区路径与我们自定义的各向异性中心更新视为同一算法；也不将官方 CPU 代码直接描述为 GPU 算子。对我们而言，最有价值的组合是：ScaNN 的即时 top-1 思路、cuVS 的 GPU 分组/工作区管理，再加我们自己的各向异性公式。

## 4. 当前实现的主要成本

### 4.1 Assignment：大量小调用与 N×500 中间矩阵

在 [compute_anisotropic_loss_batch_optim_chunked](../scann_indexing.py) 中，1M 样本、K=2000、样本块 1000、中心块 500，每轮有 **4,000 次 `torch.mm`**，每次伴随范数、多个逐元素算子和写回。

每个中心块还分配 N×500 的 FP32 `chunk_losses`，约 **1.86 GiB**；完整写入后再取 min。数据范数会在不同中心块、不同迭代重复计算。每轮另有 4 次 `torch.cuda.empty_cache()`，以及布尔索引更新最优值的动态输出操作。

这些是可由代码确认的调用/存储规模。具体 kernel launch、分配、带宽或 GEMM 哪项占主导，要用 profile 区分。

### 4.2 中心更新：2,000 个簇逐一调度

在 `update_cluster_centers` 中，每轮排序后仍按簇执行 GPU 标量边界切片、gather、加权、GEMM、两次 `eye` 构造和求解。CUDA 边界值被 Python 切片消费会引入主机读取；`torch.linalg.cholesky` 的错误检查也是同步来源。

不同簇之间没有中心求解依赖，适合批量执行。现在每轮又重新计算全库范数及两个幂次；它们只依赖固定数据与 eta，可以提前计算一次。

此外，当前 `G_j` 是 d×d 矩阵，中心更新本身的计算复杂度高于普通 k-means。即使移除 Python 调度，也仍需承担这些矩阵运算。

### 4.3 后处理与量化

聚类函数末尾排序并构造 2,000 个字典条目；benchmark 随后重新 `argsort` 并丢弃这个字典，存在重复工作。不过历史重排仅约 0.022 s，不应将其列为首要收益来源；字典构造成本包含在 partition 内，需要单独测量。

量化约 5.131 s，等聚类降下来后才会成为更显著的占比。先保持原量化路径，避免同时修改两个数值敏感模块。

## 5. 优化方向与实施方式

### P0：建立可定位瓶颈的参考路径

保留现有函数为 reference，通过可选 backend 调用新实现。冻结输入 hash、初始中心 ID、构建参数、当前环境版本和种子。

给以下阶段加 NVTX/受控 profile 标记：不变量准备、assignment GEMM、loss/argmin、排序/分组、gather、矩统计、Cholesky/solve、停止判断、字典构造、量化、重排。记录每轮 shift、空簇数、簇规模分布、fallback 数和实际迭代次数。

用带 profile 的诊断运行定位问题，正式构建时间使用关闭 profile 的独立运行。避免每个小操作后插入同步并把这些测量开销算成正式性能。先分析首轮、中间轮和末轮，再决定 P1/P2 工程投入比例。

**交付：** 分阶段时间表、GPU/CPU 时间线、峰值显存和明确的第一瓶颈；本计划中的 4,000/2,000 次调用推断获得实际 trace 核实。

### P1：缓存不变量，改用小工作区的 assignment

第一步在 PyTorch 层完成，降低调试复杂度：

1. 在单次 fresh build 内预计算原表达式的行范数、逐行 eta、`a_i/b_i`；必要时分别缓存原函数所用的范数表达式，避免随手改用平方和造成额外舍入变化。可缓存 `Y_i=a_i*x_i`；LAION 约增加 1.91 GiB，需要计入显存。
2. 复用 identity/工作区，移除内层 `empty_cache()`；用固定形状的 `where` 更新最优值，减少布尔索引产生的动态形状开销。
3. 改为以样本块为外层，每块依次处理中心块，计算后立即取 min。工作区由 `N×500` 降为 `B×C_tile`，仅写回 N 个 loss/label。
4. 优先评估 `B=8192/16384`、中心块 `512/2000`；例如 B=8192、一次覆盖 K=2000，单个 FP32 乘积块为 62.5 MiB，每轮 GEMM 调用约 123 次。实际峰值还含损失临时张量，首版不能只报乘积块大小。

随后增加 `anisotropic_argmin_cuda`：接收 FP32 GEMM 结果、范数、eta 和中心 ID 偏移，在一个 kernel 内计算损失、行归约、合并全局最优。对有限输入明确实现 `(loss, cluster_id)` 的排序关系；保持除法和 clamp，关闭近似 fast-math，验证 FMA 影响。

矩阵乘法先用 cuBLAS FP32 SGEMM/现有 PyTorch mm。若 profile 表明乘积矩阵写回仍显著，再评估支持 V100 的 FP32 SIMT GEMM epilogue 融合。不要从头手写整个 GEMM，或直接套用面向新架构的 kernel。

**等价依据：** 每对样本/中心的损失公式不变，所有中心仍参与，分块最小值可结合；变化主要来自 GEMM/逐元素计算的浮点执行顺序。

### P2：将逐簇中心更新变成 GPU 批处理

这是与 P1 并列的核心工程，建议分三步落地。

**P2a：分组与统计。**

先复用一次原 `torch.sort(assignments)`，生成 GPU 上的 `sorted_ids/offsets/counts`，保持原组内顺序作为参考。用 CUDA 根据 GPU offsets gather 数据，避免在 Python 中逐簇消费 CUDA 标量。过渡版本可以一次批量回传所有 counts 生成分桶描述符，但须计时并记录该次同步。

计算每簇 `s_j/v_j/G_j`：`s_j/v_j` 用分段归约；`G_j` 用簇内加权数据的 GEMM。按簇大小分桶，对同桶样本行做零填充，用 `bmm` 或 batched GEMM；逐步改为分段 GEMM/分桶批次，减少填充浪费。极大簇单独分块累计，空簇跳过；所有非空簇都必须完整参与。

复用 cuVS/RAFT 按 key 归约的组织思路，但不给每个样本显式生成 d×d 外积，也不对所有外积元素进行高争用全局原子加。LAION 若展开 N×d×d FP32，将接近 0.95 TiB，完全不适合作为工作区。

K=2000、d=512 时，一份完整 K×d×d FP32 矩阵约 1.95 GiB；同时持有 G、A、L 会放大显存。建议每批处理 64/128 个簇，复用矩阵与分解工作区。128 个 512×512 矩阵约 128 MiB；还需计入数据重排、库工作区和旧中心，目标是全流程在单卡 32 GiB 内留有余量。

后续才评估 CUB radix sort 或 histogram→prefix-sum→scatter。原 `torch.sort` 没有显式 stable 参数；新的排序/原子 scatter 可能改变组内行顺序和归约结果，必须单独标注与验证。不能将原子 scatter 称为逐位确定性实现。

**P2b：批量求解。**

按同一批次构造 A，在 GPU 对角线上加入 `s_j` 和 `1e-8`，保留原来的数学公式及首版算术顺序。先使用批量 `torch.linalg.cholesky_ex(check_errors=False)` 返回 L/info，再批量求解成功项；统一检查 info，对失败簇调用通用 solve，保持原失败处理语义。PyTorch 官方说明该接口在 `check_errors=False` 时避免该函数的 CUDA 同步，但下游选择失败项和求解仍需检查实际同步行为。[官方 API](https://docs.pytorch.org/docs/stable/generated/torch.linalg.cholesky_ex.html)

若 PyTorch 批量接口仍受调度限制，再包装当前 CUDA 版本可用的 cuSOLVER batched Cholesky/solve。不能假定 batched API 在 d=512 时一定更快，需要测量实际矩阵大小与簇批量。所有算子使用 PyTorch 当前 stream，管理好 tensor 生命周期和 allocator；每轮只保留算法停止判断与必要错误处理的少量主机同步。

**P2c：利用对称结构。**

G 只需计算一个三角部分，评估 SYRK/三角输出 kernel，配合只读对应三角的 Cholesky。若保留通用 solve 回退，需要补齐对称矩阵。不能因为矩阵理论上应为正定，就删除数值失败路径。对称化与 batched 求解的数值行为也要与参考实现检查。

**等价依据：** 同一轮中簇的统计与线性系统相互独立，批处理只改变组织方式；分段求和/矩阵分解的舍入误差另行验证。

### P3：仅在 profile 支持时追加的等价算法工程

以下优先级低于 P1/P2，不作为第一版必须交付项。

- **小簇的 Woodbury 求解。** 对 `A=alpha*I+beta*YᵀY`，`alpha=s_j+1e-8`、`beta=eta-1`，可用

  ```text
  A⁻¹v = v/alpha - (beta/alpha²) Yᵀ [I+(beta/alpha)YYᵀ]⁻¹ Yv
  ```

  当簇样本数远小于 d，解更小系统可能节省计算。LAION 平均每簇约 500 条，与 d=512 接近，不适合全簇统一切换。该式实数等价，浮点消减和条件数风险需单独验证，首版继续原 d×d 系统。
- **增量更新簇统计。** 若后期只有少数样本迁移，可按迁入/迁出更新 `s/v/G`，数学上等价。但反复加减可能积累误差，还需要维护前后标签、周期性完整重算与严格误差验证；取得迁移率 profile 后再决定，不能按“后期应该稳定”直接启用。
- **减少无用后处理。** 在保留默认返回接口的前提下，为内部 build 提供 CSR/排序结果复用，省去构造后立即丢弃的字典。最终搜索用的簇内排序和并列分数处理需回归检查。
- **量化融合。** 当量化成为关键成本，再融合 t 网格评分/最优候选选择，减少大临时张量；完整保留 128 个候选、floor、并列规则和旋转 RNG。新预计算仍计入 build。
- **CUDA Graph。** 先去除动态分配、Python 标量读取和数据依赖的逐簇控制，再判断是否适合捕获固定工作区的一轮。停止条件仍需每轮检查，不能为方便捕获改成无条件运行固定轮数。

### 明确排除的“加速捷径”

本计划不通过下列方式达成速度指标：减少 K/训练样本/迭代上限、放宽 tol、改普通/球面/balanced/hierarchical k-means、近似中心分配、减少量化候选、改变位数、重用旧索引缓存作为 fresh build、把新开销移到计时外。

V100 的 Tensor Core 混合精度不能直接替代当前 FP32 聚类并声称同等数值精度。多卡分片+归约可作为后续数学等价的扩展研究，但要独立报告卡数与 GPU-seconds，首轮仍对齐单卡 baseline。

## 6. 能否仅靠等价优化超过 CAGRA：计算量检查

按 LAION 的 N=1M、K=2000、d=512、100 轮估算，传统稠密实现的主要算术量约为：

| 运算 | 总量估算 |
|---|---:|
| assignment 点积：100×2NKd | 204.8 TFLOP |
| 全矩阵 G：100×2Nd² | 52.4 TFLOP |
| Cholesky：100×Kd³/3，假定全部簇非空 | 8.95 TFLOP |

这里未计入损失逐元素操作、归约、gather、排序、求解向量、同步和量化；利用 G 的对称结构可约减半其矩阵构造算术量。这是计算规模估算，不是实测算子吞吐或任意等价算法的普适下界。

NVIDIA 给 V100 NVLink 的 FP32 峰值约 15.7 TFLOP/s；以全部运算都达到峰值的理想模型计算，上述三项约需 17.0 s，再加现有量化/重排约 5.15 s，已接近 CAGRA 的 24.94 s。峰值不包含真实利用率损失。[NVIDIA V100 规格](https://www.nvidia.com/en-sg/data-center/v100/)

因此判断是：**实现层面存在明确优化空间，但“100 轮、单卡 V100、FP32、全量各向异性训练且快于 CAGRA”是有计算压力的目标。** P1/P2 后应重新计算剩余时间预算。若实测接近硬件算力约束，就重点评估对称结构、精确增量统计等减少等价计算量的办法；若仍未达标，报告实际差距，再讨论另行授权的算法变化，不能预先承诺十几倍加速。

## 7. 落地顺序与交付物

| 阶段 | 计划改动 | 交付及进入下一阶段的条件 |
|---|---|---|
| 0：冻结与诊断 | reference 路径、初始 ID/参数记录、分阶段 profile | 得到可复现的瓶颈占比和单轮实际计算/同步成本。 |
| 1：PyTorch 调度优化 | 缓存不变量、工作区复用、流式 assignment、去掉内层 empty_cache | 单步数值与标签检查通过，记录独立收益。 |
| 2：Assignment CUDA | FP32 GEMM＋loss/argmin 融合，调整 tile | 两种路径可独立切换，边界样本和 tie 测试通过。 |
| 3：中心更新批量化 | GPU 分组、分桶统计、batched Cholesky/solve，按需 CUDA/C++ | 空簇/不均衡簇/fallback 检查通过；报告显存、同步和更新耗时。 |
| 4：完整构建回归 | 接入现有 build，保留量化与搜索口径 | LAION 1M fresh build＋查询质量回归，再跑 SIFT/T2I。 |
| 5：追加优化与对比 | 根据剩余预算选择 SYRK、后处理复用、量化等 | Ours/CAGRA/GGNN 同机同口径构建对比及新版 PNG。 |

建议代码组织：`scann_indexing.py` 保留公开 API 与 reference；新 CUDA/C++ 实现放 `baseline/index_build_kernels/`，初期作为实验模块并明确其属于 Ours 构建后端；验证/诊断入口放 `baseline/`。若最终独立为根目录包，再单独扩充 Git allowlist。不把实验 kernel 混进搜索 kernel，以便逐项回溯。

默认 backend 在验收通过前保持 reference，优化后端通过显式参数选择。每阶段单独 commit，写明目的与验证证据，推送既有仓库；不提交数据、`.pt`、编译产物或第三方完整源码树。

## 8. 正确性与性能验收方案（初稿；后续授权与实测见第 9、10 节）

### 8.1 正确性分三层

1. **固定输入、固定中心/标签的单步比较。** 先验证 assignment，再验证统计量和 solve。记录 loss 的绝对/相对误差、标签一致率、`s/v/G/A` 误差、中心误差及线性系统残差。FP64 小规模计算辅助定位数学错误，原 FP32 路径用于兼容性对照。
2. **完整迭代比较。** 保存每轮 shift、分配变化率、空簇数、fallback 数与损失。出现差异时定位首次分叉：若样本最优与次优损失间隔大于两倍已验证误差界，标签应相同；近边界样本逐项分析。统计性的误差最大值不能直接当作全域严格误差界。
3. **完整索引与查询回归。** 检查倒排成员、ID 唯一覆盖、编码/旋转参数、Recall@10 和原搜索预算下的 QPS。优化仍需保留相同损失函数和更新系统，查询质量只是补充证据。

建议初始数值检查门槛：在有限、正常尺度的小规模测试中，用 `atol=1e-6, rtol=1e-4` 检查 loss/中心等 FP32 输出，同时单列逐元素最大误差；对于求和规模敏感的 G/v 和病态线性系统，使用归一化误差及残差，不能机械套同一绝对容差。门槛是待确认的工程验收草案，失败时定位原因，不自动放宽。

覆盖重复中心/并列损失、空簇、单样本簇、极不均衡簇、非整 tile 尾部、128/200/512 维、接近停止阈值的情况。零/近零范数单独检查原行为：`compute_eta` 本身可能产生非有限值，必须区分原算法的有效输入域与优化引入的问题；不在性能优化中默默修复其数学定义。

完整迭代有舍入导致的轨迹分叉时，应报告幅度与来源。若出现明显质量回退或无法解释的标签变化，阻止优化后端替换默认路径。

### 8.2 性能口径草案

- **数据/硬件：** 首轮 LAION image 前 1M，之后 SIFT/T2I 各 1M；FP32 归一化后的原数据，一张空闲 V100-32GB，三种方法顺序执行。Ours 用 TCR，CAGRA/GGNN 沿用既有环境，不升级生产环境来混入额外变量。
- **构建：** 固定原 K/T/seed/max_iters/tol/量化设置；每版三次 fresh build，计入新增预计算、GPU/CPU 工作区准备、分组、量化、重排和必要同步；不含读取、初始传输、GT 与 JIT。另报 JIT/首次初始化，避免隐藏部署成本。
- **诊断：** profile 与正式计时分开；对比 reference→P1→P1+P2 的独立收益，记录每轮耗时和峰值显存。共享服务器记录 GPU UUID、时钟/占用、环境、源码 hash；不把 profiler slowdown 当成原方法耗时。
- **正确性 GT：** 沿用各数据集已确认的独立 query、cosine 精确 GT 及数据 hash。新增优化不改变 GT；若输入 hash 不匹配则停止并核对。
- **查询：** 前 1000/10000 条独立 query，原 GPU 预处理＋完整搜索＋GPU top-10，预热 2 次、3×3 平均；初始传输/回传不计入 QPS。沿用已确认 runner 和 JSON 中完整搜索网格，报告每版最大 Recall 与所有原始点，不额外扩展参数。
- **tile 调优：** 初拟 assignment B=8192/16384，C_tile=512/2000，求解簇批量=64/128；它们是执行参数，仍要把扫描范围随新评测方案一起确认。保持原 1000/500 assignment 作为参考，不在所有参数组合上重复完整百轮构建。
- **质量草案：** 原搜索预算下逐点报告 Recall 变化；建议以绝对 Recall 降幅超过 0.001 为需调查的回归触发线，并比较完整曲线。该门槛不替代算法等价检查，正式接受阈值需实施前确认。
- **最终指标：** 完整 build 均值/标准差、聚类/量化/重排、峰值显存、实际迭代次数、查询 QPS–Recall；单独报告是否超过 CAGRA、GGNN。展示 Recall 0.85–0.99，保存全量点。

**授权边界：** 本节记录初稿方案；用户随后批准了第一阶段实现和测试，结果见第 9 节。新增评测按 [AGENTS.md](../AGENTS.md) 提交工作负载、GT、计时边界和扫描范围供用户确认。

拟新增结果目录 `V100/index_build_optimization/<run_id>/`：`CONFIG.json`、`CORRECTNESS.json`、`PROFILE_SUMMARY.md`、各阶段原始 JSON、`REPORT.md`、`BUILD_TIME.png`、`QPS_RECALL_CLEAN.png`。大 trace 放忽略的本地缓存目录，仅入 Git 其摘要与定位信息。只生成 PNG；QPS 图横轴 `recall@10`、纵轴 `QPS`、图例 `Ours`，不显示 faint raw points；历史图保持原样。

## 9. 第一阶段实现与结果（2026-09-19 至 2026-09-20）

### 9.1 批量更新的含义与核心思路

“批量更新”指一次 k-means 迭代中，把样本分配到簇之后，按簇大小将多个簇分组，补零形成规则的批次，用 GPU batched GEMM 一次计算各簇的统计量，并用 batched Cholesky/solve 同时更新多个中心。它描述的是**建索引阶段的中心更新批处理**，与用户查询的 batch size 无关。

优化还缓存样本范数、簇权重和工作区，使用融合的 assignment loss/argmin CUDA kernel，减少 Python 循环、临时张量和主机同步。各向异性损失、中心更新方程、初始化、空簇处理、停止条件、100 轮上限和 8-bit 量化设置保持不变；批量浮点归约改变了舍入顺序，因此它属于实验后端，不能仅凭建索引加速就认定与 reference 逐位相同。

### 9.2 三次完整构建的建索引时间

LAION、SIFT、T2I 均为 1M、单卡 V100；计时包含新增预计算/工作区、聚类、量化、重排和必要同步，排除数据读取、初始传输、GT 和 JIT。每个 Ours 后端三次 fresh build，图方法数值来自此前同数据哈希的历史运行，尚未在本轮重跑。

| 数据集 | Ours reference（s） | Ours compatible（s） | Ours batched（s） | CAGRA（历史 s） | GGNN（历史 s） |
|---|---:|---:|---:|---:|---:|
| LAION | 262.969 ± 14.211 | 138.037 ± 0.163 | **42.392 ± 0.125** | 24.936 | 98.838 |
| SIFT | 185.217 ± 0.346 | 109.721 ± 21.132 | **9.457 ± 0.016** | 25.462 | 13.913 |
| T2I | 207.369 ± 10.531 | 100.703 ± 5.018 | **15.370 ± 0.051** | 26.302 | 39.402 |

相对 Ours reference，batched 后端加速 6.20×（LAION）、19.59×（SIFT）和 13.49×（T2I）。SIFT 上比 CAGRA 快 2.69×、比 GGNN 快 1.47×；T2I 上比 CAGRA 快 1.71×、比 GGNN 快 2.56×。LAION 上已比 GGNN 快 2.33×，仍比 CAGRA 慢 1.70×，所以“全面快于两个图 baseline”尚未达成。CAGRA/GGNN 的历史时间用于定位，严格同场结论需要后续在相同环境重跑。

带数值标注的建索引对比图为 [`BUILD_TIME_BASELINES.png`](../V100/index_build_optimization/20260919/BUILD_TIME_BASELINES.png)，完整 paired build 图为 [`BUILD_TIME.png`](../V100/index_build_optimization/20260919/BUILD_TIME.png)。

### 9.3 QPS–Recall 回归结论

Compatible 后端的完整搜索状态与 reference 逐位一致，188 个查询点的 Recall 全部一致；QPS 比例的中位数为 LAION 1.005/0.996、SIFT 1.004/1.004、T2I 1.089/1.040（batch=1000/10000）。共享主机负载和顺序运行可能影响计时，仍需同卡交替复测来判断差异来源。

Batched 后端的 Recall 发生小幅变化：最大绝对下降为 LAION 0.00200、SIFT 0.00260、T2I 0.00130（即 0.20、0.26、0.13 个百分点）；SIFT batch=10000 的所有点反而提升 0.00071–0.00183。QPS 中位数相对 reference 为 LAION 1.003/0.987、SIFT 1.001/0.997、T2I 1.085/1.045，最低点分别为 0.988/0.972、0.986/0.981、0.999/1.000。由此可见查询吞吐整体保持同一量级，部分点有提升，部分点有回退；当前不能写成“QPS–Recall 完全不受影响”。

首轮新版曲线（无 faint raw points，纵轴统一使用 `k` 刻度）为 [`QPS_RECALL_BASELINES_K.png`](../V100/index_build_optimization/20260919/QPS_RECALL_BASELINES_K.png)；它展示 batched Ours 与历史 CAGRA/GGNN。所有原始点、逐点差异和计时保存在 [`REPORT.md`](../V100/index_build_optimization/20260919/REPORT.md) 与 [`QUERY_COMPARISON.csv`](../V100/index_build_optimization/20260919/QUERY_COMPARISON.csv)。

### 9.4 当前结论与下一步

本阶段已经完成优化代码、数值边界测试、三数据集各 9 次完整构建和 564 个查询点回归，结果及源码 hash 见 [`VALIDATION.json`](../V100/index_build_optimization/20260919/VALIDATION.json)。下一步按相同搜索预算比较 reference 与 batched 的等召回 frontier，优先检查 batched 的数值分叉和 LAION 与 CAGRA 的建索引差距；在确认曲线不退化后，再考虑将 batched 设为默认后端并在同卡重跑 CAGRA/GGNN。

## 10. 第二阶段：迁移驱动的增量统计（2026-09-20）

用户要求进一步缩短 LAION 构建时间。第一阶段三次 batched 构建中，聚类约 37.285 s、量化约 5.100 s、重排约 0.006 s。保留当前量化时，要低于历史 CAGRA 24.936 s，聚类需降到约 19.83 s。第二阶段已完成百万规模验证，完整构建32.208s，仍未快于CAGRA；实测见10.3。

### 10.1 依据与实现

- 第一阶段 [`migration_diagnosis.json`](../V100/index_build_optimization/20260919/migration_diagnosis.json) 第100轮仅364个样本换簇，涉及314个簇；旧batched每轮仍重算所有非空簇。这支持实现P3增量统计，但不保证新浮点轨迹的迁移率相同。
- 新增 opt-in `cuda_incremental`（`baseline/index_build_kernels/incremental.py`）。每个fresh build缓存 `G_j/v_j/s_j`，从旧簇减去迁出行贡献、向新簇加入迁入行贡献；保留成员不变簇的中心，仅对受影响非空簇求解。仍覆盖全部训练样本和全部中心，不减少迭代上限。
- 以目标簇为key分组，再用signed batched GEMM计算迁移贡献，不展开 `N×D×D` 外积。分组组织参考本地cuVS `update_centroids/reduce_rows_by_key`；增量公式由本项目实现。此前核对的 [ScaNN GMM源码](https://github.com/google-research/google-research/blob/master/scann/scann/utils/gmm_utils.cc) 用于参考块内聚合，不直接替换各向异性算法。
- 第一轮、之后每20轮，或迁移量超过总样本1/8时完整重算。周期重算限制累计加减长度，不是严格误差保证。空簇统计置零并保留旧中心，恢复非空时累加有效贡献；每轮统一回传求解状态，保留Cholesky失败时的通用solve回退。
- 新增持久显存主要是 `K×D×D` FP32 Gram矩阵，LAION约1.95 GiB。分配和初始化计入构建；原量化、搜索、全中心assignment、初始化RNG、tol和最终返回时序保持不变。

### 10.2 已完成与待验收

- 已实现新后端、以旧batched为对照的配对runner，以及 `baseline/diagnose_incremental_build.py`。诊断在第1/20/21/40/60/80/100轮对同一labels进行完整FP32重算，检查中心误差和抽样FP64线性系统残差，与正式计时分开。
- GPU数值测试已通过：128/200/512维各12次更新，覆盖迁移/无迁移、空簇恢复、完整refresh、FP64统计检查与非正定solve回退；另验证公开接口四轮聚类。入口 `baseline/test_incremental_build.py`，最终结果 [`incremental_numerical_v2.json`](../V100/index_build_optimization/20260920/incremental_numerical_v2.json) 含源码hash。最大中心绝对误差4.32e-7，Gram相对FP64重算的最大绝对误差3.47e-7（仅该测试范围）。既有GPU数值测试与7项CPU语义测试也通过。这不代表百万数据性能或查询质量已验收。
- 用户已明确确认新诊断/性能口径（2026-09-20）：LAION 1M、单卡V100、K=2000/T=.1/seed=100/100轮上限/tol=1e-5、原8bit量化；tile=16384×2000、solve batch=128、refresh=20。旧batched与新后端各3次完整构建，含新增预计算/工作区/聚类/量化/重排，排除读取/初始传输/GT/JIT；原独立query、cosine GT、历史全部top_c、batch1000/10000、预热2次＋3×3计时。不增加搜索预算。
- 正式百万评测已完成；尚未达到“快于CAGRA”的目标，查询曲线整体接近但有小幅回退，默认后端仍为reference。

### 10.3 百万规模正式结果（2026-09-20运行，09-21归档）

完整原始数据：[`LAION_incremental.json`](../V100/index_build_optimization/20260920/LAION_incremental.json)；[汇总报告](../V100/index_build_optimization/20260920/LAION_INCREMENTAL_REPORT.md)。物理GPU1，同一V100上顺序执行，两后端各3次fresh build和88个查询点，未扩展搜索参数。

| LAION 1M | 三次完整构建(s) | 均值±样本标准差(s) | 聚类均值(s) | 量化均值(s) |
|---|---|---:|---:|---:|
| 旧batched | 42.181 / 42.235 / 43.228 | 42.548 ± 0.589 | 37.191 | 5.335 |
| 新incremental | 31.927 / 32.766 / 31.932 | **32.208 ± 0.483** | 26.852 | 5.349 |
| CAGRA（09-14历史） | 详见历史JSON | 24.936 | — | — |
| GGNN（09-14历史） | 详见历史JSON | 98.838 | — | — |

**构建结论：** 增量版本相对旧batched加速1.321×，耗时减少24.3%；比历史CAGRA仍慢7.272s（约29.2%），还需把当前总耗时削减约22.6%才能追平。图方法未本轮复测，不把此表称作同场四方法比较。新旧全流程峰值allocated显存均约11.97GiB（峰值可能来自量化阶段，不能据此认为新增Gram缓存没有开销）。

**查询结论：** B1000/B10000同top_c的QPS比值中位数1.0000/0.9968，最低0.9953/0.9848；Recall变化范围分别[-0.00140,+0.00140]、[-0.00078,+0.00032]。最大Recall分别由0.98880/0.98749变为0.98740/0.98703。曲线总体接近，不能写成严格完全无回退；例如B10000、Recall≥0.97的最快实测吞吐低约3.38%，新旧实际Recall分别0.97058/0.97004，并非严格等召回比较。全部176个点的计时组CV最高3.77%，无CV>20%点，仍有顺序测量/共享主机局限。

**数值与数据检查：** 独立百轮诊断未触发Cholesky回退，7个检查点最大中心绝对差1.61e-6，抽样簇系统的最大FP64相对残差3.17e-7。6次构建、176个查询点的数据/源码hash、ID有效性、计时算术与历史预算覆盖检查通过；检查通过不等于性能目标通过。

**下一步优先级（尚未实现/评测）：** 分配仍约16.68s/百轮，增量中心更新约9.80s（诊断值）。优先研究缓存未变化中心的距离、只重算变化中心列的全局精确argmin，保留全部中心候选；需要评估额外N×K缓存约7.45GiB及重算触发条件。另可分析仍约5.35s的量化候选计算融合。它们是候选方向，未证明能将总时间压到24.94s以内，新评测范围仍按项目约定确认。

图表仅PNG、QPS纵轴统一k：

- [优化前后QPS–Recall](../V100/index_build_optimization/20260920/LAION_INCREMENTAL_QPS_RECALL.png)
- [Ours与历史图方法QPS–Recall](../V100/index_build_optimization/20260920/LAION_INCREMENTAL_QPS_RECALL_BASELINES.png)
- [完整建索引时间对照](../V100/index_build_optimization/20260920/LAION_INCREMENTAL_BUILD_TIME.png)
