# T2I 中心更新 CUDA 融合消融

用户于2026-12-01确认继续按profiling后的计划落地，沿用此前提出的四配置范围。

- T2I归一化FP32 1M×200，K2000，共享原实际seed100初始中心，T=.1、100轮上限、tol1e-5。
- cached分配、增量中心统计、每20轮或迁移>N/8刷新、solve_batch64均不变。
- baseline：CachedBuilder；stats：仅统计写回融合；system：仅方程构造/中心写回融合；both：两者组合。
- 同一空闲V100、独立进程串行，每配置3次fresh分区，交替正反序，减少顺序偏差。
- 从GPU输入/初始中心就绪计时，包含预计算、工作区、全部分配/更新、最终重新分配、倒排整理和同步；排除IO、归一化、H2D、JIT、结果审计，不含量化和查询。
- 每次保存中心/标签/倒排/计数及中心位移轨迹hash，必须与原版一致；记录原始耗时、活跃和预留峰值。
- 另各跑一条独立诊断轨迹，采样第21/50/100轮中心更新的真实CUDA kernel时间与启动数；profiling结果不作为正式分区时间。
- CUDA候选已通过128/200/512维9组小规模逐位检查，包含增量/刷新/空簇/非默认stream/求解回退。百万完整输出再检查。
- 结果：`V100/index_build_optimization/20261201_center_update_fusion/`；大型trace和源码快照：`.cache/center_update_profile/20261201_fusion/`。
- 本轮只验证这两项融合；扩大求解batch/GPU分桶等新参数留待后续确认。生产默认保持原版，候选通过显式FusedCenterBuilder调用。
