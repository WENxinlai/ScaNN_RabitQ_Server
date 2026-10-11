# 第九轮：LAION大batch寄存器预取

用户于2026-10-11明确确认：LAION1M×512、单张空闲V100、同一P0索引；独立query前10000、cosine精确GT、k10。原版、当前v6 q32 alias和v7 q32寄存器预取版，均无context。只改变扫描实现，保留历史源码与默认reference。

先top_c79/180/512消融，再固定唯一预取候选重放全部44历史预算；即使三点消融回退也保留完整候选数据，最终只有全预算无回退才接纳。不逐点拼接配置，不重测CAGRA或扩其他场景。

正式计时预热2次＋3×3，沿用query cast/pad/rotation均值＋完整pipeline均值，含任务准备/扫描/最终GPU top-k；不含读取、统一归一化、初始传输/结果回传、GT、JIT及构建。全部方法输入相同。异常（计时组跨度>8%）或候选回退时反序复核并合并所有组。固定索引新建一次，七张量哈希与P0核对，不作为三次建索引评测。

新方法没有静态索引预打包或shared双缓冲。runner构造的历史context只单列准备时间，查询不使用。16项边界/同分/stream/context检查、全套memcheck和focus racecheck/synccheck通过后启动性能。要求原始候选、最终ID/分数/Recall一致；正式性能与插桩周期分开。

入口：先`bash baseline/run_query_prefetch_checks.sh 5`，再`bash baseline/run_query_round9.sh 5`。结果目录禁止覆盖。PNG only，保留原始组和历史图。
