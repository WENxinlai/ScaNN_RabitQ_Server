# 完整分区再profiling与后续优化候选（2026-12-01）

目标：进一步降低各向异性分区时间，争取低于受控普通KMeans。
当前T2I融合求解256版本10.483819秒，普通/球面历史8.218/8.332秒；需要降低约21.6%
才能低于历史普通值。是否能达到由同卡重测及全流程成本决定，不预设胜出。
本轮新批准范围见PROTOCOL.md。以下是文献启发与待验证方向，不等于已实现的性能结论。

## 现有证据与缺口

求解64→256已降低完整分区6.11%。上一轮仅第21/50/100轮中心更新CUPTI，
尚不足以分解10.48秒里的分配、更新、同步与最终整理。更多batch或工作区复用未更快。
本轮因此回到完整100轮，按正式计时、事件诊断、CUPTI轨迹三条独立路径测量。

当前分配cached.py会重算变化中心的损失列，并每轮扫描完整N×K损失缓存作argmin；
中心更新仍有argsort/bincount、counts.cpu、按桶创建GPU ID、gather和多个逐元素算子。
这些是代码中的成本来源，实际优先级需由新诊断确定。

## 方向一：融合数据收集、加权和统计准备

`FusedCenterBuilder._statistics`目前先gather样本，再生成有效掩码、权重、加权样本，
随后bmm计算Gram及独立一阶归约。可将按簇ID读取、边界处理和加权合并，输出bmm需要的布局；
优先保留现有bmm与归约顺序，以维持数值兼容。再评估GPU上生成桶/元数据以减少CPU同步。

[Large scale K-means clustering using GPUs](https://doi.org/10.1007/s10618-022-00869-6)
利用批处理、数据布局和充分统计量组织工作，但其中的均值更新不能直接代替我们的各向异性矩阵统计。
借鉴的是减少数据搬运和冗余统计的组织思想。优先级取决于本轮gather/metadata占比。

## 方向二：专用批量Cholesky及求解融合

[Kurzak等，Implementation and Tuning of Batched Cholesky Factorization and Solve for NVIDIA GPUs，2016](https://pure.manchester.ac.uk/ws/portalfiles/portal/47908959/imple_tuning_batch.pdf)
针对大量小SPD方程和单rhs，讨论批量并行、共享内存/寄存器及分解和前后代入设计。
其主要矩阵范围5–100，小于本轮D200，论文加速数字不能直接外推。

[Abdelfattah等，Performance Tuning and Optimization Techniques of Fixed and Variable Size Batched Cholesky Factorization on GPUs，2016](https://icl.utk.edu/files/publications/2016/icl-utk-879-2016.pdf)
研究GPU内部进一步分块/融合，减少小矩阵多kernel往返。可考虑方程构造＋分解＋单rhs求解＋中心写回。
D200完整FP32矩阵160,000字节，无法直接把整个矩阵放进V100单block共享内存；需要分块，
不能机械设计“一block完整矩阵全部共享”。

[cuSolverDx官方](https://docs.nvidia.com/cuda/cusolverdx/)
支持在kernel内执行分解/求解以减少全局内存往返。
[版本限制](https://docs.nvidia.com/cuda/cusolverdx/release_notes.html)：0.4起移除SM70，需CUDA13；
[0.3描述](https://docs.nvidia.com/cuda/cusolverdx/0.3.0/api/description_ops.html)保留Volta支持，
仍需单独核查工具链、矩阵大小和API。当前没有安装或运行替换求解器。
求解数值路径改变可能影响逐位结果，需要单独批准数值验收范围；不能用Recall近似替代方程残差检查。

## 方向三：分配阶段减少损失缓存往返或安全剪枝

[Taylor和Gowanlock，Accelerating the Yinyang K-Means Algorithm Using the GPU，ICDE2021](https://jan.ucc.nau.edu/mg2745/publications/Taylor_Gowanlock_ICDE2021.pdf)
比较不同剪枝强度，说明少做距离计算与GPU规则执行之间有权衡。普通L2的距离界不能
直接用于样本依赖的各向异性度量。若分配占主导，先评估融合损失写入与局部最优、减少单独全矩阵读遍；
并结合已有top1缓存实验判断是否值得继续。进一步的中心移动界需重新推导和处理浮点安全裕量。
单纯改为只访问部分中心会改变目标分配，不纳入本轮。

## 方向四：更新方程的代数结构（较后）

我们的A=sI+(eta-1)G，b由簇内一阶统计给出。少量迁移可增量更新G，但sI也会变化，
所以直接把整个A更新当成少数rank-one Cholesky更新并不充分；还需处理全维对角平移。
共轭梯度/低秩近似/低精度迭代修正可减少成本，但会改变数值路径或求解精度。
暂不优先采用，先确认精确路径剩余成本；需额外验证残差、聚类轨迹和最终质量。

## 决策原则

按完整任务收益排序，算出各阶段即使全部消除的理论上限，再决定是否投入专用kernel。
若中心更新剩余成本不足以补齐与KMeans的差距，优化应同时覆盖分配和任务准备。
普通KMeans本身也可继续优化；超过某个受控实现只表示该配置比较结果，不能推广为算法复杂度更低。

## 本轮完成后的优先级修正

同卡正式均值：普通8.473秒、球面8.510秒、当前各向异性10.489秒，需要再降低19.22%。
第50轮实际kernel中分配约88.5%，第100轮约91.0%；损失缓存写入和全表argmin合计分别38.78/29.74ms。
故优先推进上文方向三中的**缓存更新＋argmin融合**，其次统计输入准备，再考虑专用求解器。
证据与诊断时间边界见`V100/index_build_optimization/20261201_partition_reprofile/INTERPRETATION.md`。
新消融已获得明确确认，协议见`baseline/cached_assignment_fusion/PROTOCOL.md`；是否接纳以完整分区结果为准。
