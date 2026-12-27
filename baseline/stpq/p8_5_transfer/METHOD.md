# P8.5 · 有限同字节复核

在 P8 4c7eea30 上复用原生 individual 和 b3，继承 V2 折参数与测量流程。原 P8 入口仍可用，P7.6 回退经 P8 的 Q 路径。此目录的主版由 DECISION_LOCK 决定。只在建库时运行。

## 方法

```text
X: train = all valid rows
Y: train = CPU torch.randperm(nonzero_n, seed)[:512000]
Initial centers = first 2000 of the same permutation in both arms
Train b3 for 20 iterations, assign all valid rows and rebuild CSR
Fit PCA from 100000 base residuals using the uncentered second moment
Run unchanged two-tier V2 with the original 128 queries and CPU cost weights
If rejected or tier one or review disabled, return that decision
Check exactly one neighbor (h+32,m-96,t+64)
If invalid, unsupported or bytes differ, keep the initial choice
Fix two or fewer integer work points per target and shape from pass one
Review both on 256 disjoint base queries, without exposing test data
If exactly one covers all goals, use it
If both cover, change only for strict top-goal cost improvement without other regressions
Otherwise keep original, flag low confidence if neither covers
Encode the selected index once by V5G Gather
```

候选位数变化为 16×32−8×96+4×64=0。码字以外的项目由同一 resident 函数复算并与实际 inventory 校验。原子范围为一条建库请求，预算、缓存和回放不跨实例。复核锁点来自首轮模型覆盖减分差损失，在首轮最后访问范围内选预计成本最低的合法达标点，补相同 R 的下一档 C。补算邻居首轮缺失的前缀时包含增量耗时。每目标每候选最多两个判定点，按原始 ID 去重，只编码所需 Top-R 并集，用相同融合精排恢复排名。模型成本采用冻结的首轮系数和当前实扫统计。原 V2 的 E2、归一化误差和近边界回放机制均未重新训练。

使用 seed 2026 的 P5 固定 512 抽样序列，去掉首轮 ID，再取前 256。全库 FP32 分块 GT 和局部截断前均排自身，保留其他重复项。精排命中属于候选集合，候选上界和最终召回是嵌套条件。2560 个命中位置中一个对应 0.0390625 pp。复核样本参与选择，bootstrap 仅作描述，不能据此确认 0.016 pp 的差异。Tier 1 误放与没有合适相邻切分是已知盲区。

## 评价

控制使用 P8 S 的同一切分。旧共享扫描图来自 draw/draw_partition_quality_presentation.py 读取的 V100/partition_opt/e2e/ALL_POINTS.csv，旧 LAION、SIFT、GIST 的 FP16 全维扫描，C 为 32、48、64、96。与后来的 spherical_cuda_p3b_refresh 严格 20 轮图以及 P8 三份随机划分分开。前者不提供本轮压缩索引的最终召回、QPS 或同索引配对样本。N 无原始扫描行数时留空。

F 为原全量球面和 V2，P 为统一冻结版本。建库实测为从 GPU 归一化底库到索引就绪的同步时间，采样、初始化和训练合在 train_time，最终全库分配和 CSR 合在 final_assign_and_layout_s。V5G 编码计入查询初始化。子项有嵌套，不能直接求和。峰值取 NVML 进程采样，可能漏掉瞬时高点。查询额外峰值为 Torch 统计。计时外保留每份主版的中心、标签、PCA 与全量哈希，评测进程重新物化并逐字段核验。检索不读 FP32 底库，单独的相同 Top-R 精确复排仅用于归因。

小池对同一实例比较 P、P7.5 单级 B 和 P8 预锁固定控制。仅以达到全部目标的同一索引为分母，最大化该索引各目标相对逐目标上界保持率的最小值。有限点缺失不代表整个参数域无解。首种子为开发种子，其余仅为分区种子留出，查询仍相同。不得把不同范围的 75 项结果解释为原 P8 全网格复现。

## 复用边界与限制

原 P8 冻结球面状态用其独立 SHA256 还原，代码检查中心、标签、原始 ID 和变换。原始共享 FP16 图使用至多 100 轮的球面方案，本实验训练固定 20 轮。Y 的 512000 来源为 2000×256，取 CPU randperm 的整数前缀，避免按浮点比例截断少一行。分区的采样、初始化、中心更新与全库分配继续使用 P8 的 b3。CPU randperm 种子和训练行数是对旧函数的局部参数化，见 worker.seeded_fit。

对每个实例，单级 B 与固定控制只供评价，计时外重建索引。发现阶段对同一分区内相同切分及参数去重。各自选择达标点后，使用按轮分块的独立复测时间，比例为分母延迟中位数除以分子延迟中位数。每轮两个方向始终一并重采样。统一参考允许更大的字节上限，保持率不表示与 cuVS 吞吐之比。扩展只用发现阶段规则判断，复测落入边界或跌线均不改选。首种子缺工作点时留出种子用 C=1024、2000 与 R 的最大合法值。每一次观测的 R 均固定在相应迁移规则中。测试查询跨种子相同。

时间单位为秒，显存 MiB 使用 2 的 20 次方为分母。计时的正式校准与复核见 BUILD_TRIALS 和 SEED_REVIEW。原 V2 有限候选中的 128 条伪查询不能与复核的 256 条混为同一估计。复核扫描为两个候选共享所需的 C 前缀，只有预锁最多两点进入每目标判定。分段 NMSE 在同一量化坐标系按全库平方误差与残差能量之比计算，按原始 ID 对齐。GIST 的零向量处理沿用 P8，未使用放宽并列规则提高结果。
