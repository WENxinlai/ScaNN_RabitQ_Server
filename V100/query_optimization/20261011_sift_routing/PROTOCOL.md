# 第十二轮：SIFT 小 batch GPU 任务整理融合

用户于2026-10-11确认该网格。GPU5单卡V100，SIFT 1M、独立query前1000条、cosine精确GT、k=10、固定P0索引。原版无context；当前v9和新v9均使用同一context，扫描CUDA保持不变。候选仅将任务排序/张量整理替换为GPU计数、前缀和、分发；不增加搜索预算。

先top_c=20/40/80，再固定候选重放全部25档历史预算，包含低Recall区间。预热2次＋3×3计时，query预处理均值加完整pipeline均值；包含全部query相关准备、临时工作区分配、扫描与GPU最终top-k。排除读取、初始传输/回传、GT、JIT、build；context成本单列build/load。出现组间波动>8%或候选回退时反序复核，保留合并所有样本；全预算不回退才接纳，不逐预算拼接。

核对所有ID/分数/Recall、无效/重复ID，索引七张量、输入/GT和源码SHA；每组测量前后检查GPU独占并持续采样。先完成28项正确性/memcheck、7项racecheck/synccheck，包括空簇、边界、同分、重复分发、真实context与非默认stream。原版路径与全部历史kernel保留。基线和其他场景不重测，最终图标注历史来源。
