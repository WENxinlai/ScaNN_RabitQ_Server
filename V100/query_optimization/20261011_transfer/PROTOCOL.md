# 第七轮：共享布局迁移验证（2026-10-11）

用户最新选择：**先只测 LAION 小 batch 与 SIFT**。T2I 暂缓，不启动其性能任务。

- LAION 1M×512、batch1000；SIFT 1M×128、batch1000/10000。同一空闲V100，LAION→SIFT独立进程严格串行，每个数据集固定同一索引，七张量指纹对齐P0。
- 独立query前1000/10000、cosine精确GT、k10。索引沿用历史cuda_cached/fused及参数；只准备一次，不作为新三次建索引测量。
- 原版reference无context；当前接纳版LAION为scan_v3_q32_d128_both、SIFT为scan_v3_q64_both，均带context。四个候选为scan_v6_q32_layout/alias及scan_v6_q64_layout/alias，同样带context。现有CUDA不修改。
- LAION诊断top_c=77/176/512；SIFT1000为20/40/80，SIFT10000为20/32/96。来自历史≥.90/.95/.98的最快实测点。先6配置×3预算，三点均不低于当前版者按QPS比值几何均值选胜出配置；随后每个batch固定胜出配置重放全部历史top_c（LAION44，SIFT各25），连同原版和当前版配对。
- 预热2次＋3组×3次。沿用原manual口径：cast/pad/rotation均值＋完整pipeline均值；包含query预处理、任务准备、扫描、最终GPU top-k。排除读取、归一化、初始传输、结果回传、GT、JIT及构建；context静态准备成本单列归build/load。
- 对照所有已测ID/分数/Recall，要求一致，无非法/重复ID。计时组极差>8%或候选慢于当前版时反序复核，合并保存全部样本。全预算候选无回退才接纳，否则该batch整条曲线保留当前版，不逐点拼接。
- 复用源码SHA一致的第六轮366项正确性/memcheck、75项racecheck/synccheck安全证据；新增context与v6组合的小规模正确性及memcheck验证，随后正式百万评测。所有步骤串行，GPU监测出现其他进程则停止并保留原始数据。
- 不新增搜索预算、不重测baseline，不修改默认reference。原始JSON/log/GPU监测、审计与两张PNG输出本目录，旧图保留；原版/优化版仅两条线，五方法汇总只更新本轮三组Ours，LAION大batch复用第六轮，T2I及其他baseline复用历史并记录来源哈希。
