# 用户批准的最新版SIFT小batch profiling

SIFT 1M×128、batch=1000、GPU5、固定同P0索引、独立query/cosine精确GT/k10。top_c=20/40/80，对应Recall约.906/.958/.981。对比原版、v6 q32 alias/context、当前v8 q32 prefetch/context。预热2次＋3×3；正式QPS为预处理均值＋完整pipeline均值，包含选簇/任务准备/扫描/最终GPU top-k，排除IO/初始传输/GT/JIT/build/结果回传。静态context准备单列build/load。

分阶段CUDA event、完整连续墙钟、CUPTI trace、扫描内部周期、硬件counter均另测，不计入正式QPS。硬件counter采v8的三个预算及v6 c40，同一预热后的扫描输入，nvprof多pass replay。不修改kernel，不重测其他场景或baseline。ID/分数/Recall与原版一致，波动组反序复核并合并保留。保存所有原始日志、来源SHA与GPU进程记录；仅生成分阶段PNG，诊断点不替换完整QPS曲线。
