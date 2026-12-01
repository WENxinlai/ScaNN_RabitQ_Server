# 损失缓存更新＋argmin融合：用户已确认的消融

T2I归一化FP32 1M×200/K2000，同实际seed100初始中心，T=.1/最多100轮/tol1e-5。
固定两项中心更新融合＋求解256/统计batch64/no workspace reuse，cached分配与refresh20或迁移>N/8规则。
当前版与融合版各3次fresh完整分区，GPU5独立进程串行，中间反序。
计入预计算、工作区、全部迭代、最终分配、倒排整理及同步，排除IO/归一化/H2D/JIT/质量审计。
无量化、无查询、不扫新算法参数。内存为PyTorch活跃/预留峰值，包含输入和N×K损失缓存。

小规模检查先验证128/200/512维、稀疏变化、完全不变、尾块、NaN/Inf/并列/非默认stream；
再独立1M双路径100轮核对每轮标签/损失/中心/统计量，均逐位一致才进入正式测量。
正式最终中心/标签/倒排/计数/位移hash对齐既有b256_0。正式计时不包含任何正确性比较。
两条独立CUPTI轨迹采样1/21/50/100轮，仅实际kernel计时，与正式计时分开。

实现保持GEMM形状和FP32逐算子顺序、最小ID并列优先、NaN行(-1,inf)。
完整缓存仍保留，本轮不声称减少缓存容量。额外K长的逆映射和输出分配计入正式时间。
生产默认不变，入口：python -m baseline.cached_assignment_fusion.run queue --gpu 5。
结果V100/index_build_optimization/20261201_cached_assignment_fusion/；大型输出/trace/源码快照在.cache/center_update_profile/20261201_cached_assignment_fusion/。
