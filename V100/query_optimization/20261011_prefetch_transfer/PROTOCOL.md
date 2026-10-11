# 第十轮寄存器预取迁移：已确认评测口径

用户明确同意“LAION与SIFT串行验证”。LAION 1M/batch1000，SIFT 1M/batch1000及10000；同一张空闲V100 GPU5，独立进程串行，各数据集固定同P0索引。独立query、cosine精确GT、k=10。

- LAION：reference、当前v3 q32 D128、现成v7 q32 D512预取。
- SIFT：reference、当前v6（小batch q32、大batch q64）、新增D128 v8 q32/q64预取。
- reference无context；优化版沿用context。预计算静态缓存不含query答案或路由，准备时间单列归build/load。
- 先历史Recall≥.90/.95/.98对应top_c，LAION另含43/64；随后每batch固定诊断几何均值最佳的新候选，重放全部历史预算：LAION44、SIFT各25。即使候选诊断有回退，完整预算仍保留其证据。
- 预热2次＋3×3；沿用原manual的query预处理均值＋pipeline均值，包含任务准备、扫描和最终GPU top-k；排除IO/初始传输/回传/GT/JIT/build。数据归一化沿用已有输入准备口径。
- 时间组极差超过8%或候选慢于当前版则反序复核，保留并合并全部计时组，不筛选快样本。
- 要求ID/分数/Recall一致。全历史预算均不低于当前版才接纳；否则保留当前配置整条曲线，不逐点拼接。
- 不扩T2I、不重测其他baseline。图中LAION大batch复用第九轮、T2I复用第八轮，baseline沿用历史，文件SHA记录来源。只生成新PNG，保留旧图。

实现：v7原文件保留；新增独立D128 v8，每线程4个uint32预取，16候选块布局、Q32/Q64，共享内存12/20KiB。默认reference保留，实验后端显式选择。先安全检查，再百万规模计时。
