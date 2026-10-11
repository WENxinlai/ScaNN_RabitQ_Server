# 第八轮：T2I现有最新版后端验证（2026-10-11）

用户在第七轮结束后明确要求“接下来在T2I上验证目前最新版代码”，执行此前已向用户列出的T2I网格，不增加新实现或搜索预算。

- T2I 1M×200（量化补齐256维）、独立query前1000/10000、cosine精确GT、k10、单空闲V100；同一索引、两个batch串行，七张量指纹对齐P0。
- 对比reference、scan_v5_q64_warp、scan_v6_q32_layout/alias、scan_v6_q64_layout/alias，共6配置，均无context。T2I此前没有接纳过v5/v6，当前基线为reference，v5仅为对照候选。
- 三个历史诊断top_c=24/48/160（≥.90/.95/.98最快历史点），对比六配置。以reference为基准，仅三点均不回退的候选按QPS比值几何均值选胜出；固定每batch胜出配置重放全部25个历史top_c，与reference/v5对照，全部原始点保留。全预算无回退才接纳，否则保留reference；不逐预算拼接。
- 预热2次＋3×3。沿用manual预处理均值＋pipeline均值，计入query cast/pad/rotation、任务准备、扫描及最终GPU top-k；排除IO、归一化、初始H2D、D2H、GT、JIT和build。没有新静态缓存成本，仅准备一次固定索引，不报告新三次建索引耗时。
- ID、分数、Recall要求一致，无非法或重复ID；计时组极差>8%或候选低于reference时反序复核、合并全部样本。GPU竞争则中止并保留数据。
- 既有CUDA不修改，复用SHA一致的366项正确性/memcheck与75项racecheck/synccheck（已含D256）证据；正式数据上逐点核验输出。
- 原版/最终两线PNG与六panel五方法汇总PNG。本轮仅替换T2I Ours，LAION/SIFT沿用已接纳的第六/七轮；baseline不重测，来源路径与SHA逐panel记录。旧图保留。
