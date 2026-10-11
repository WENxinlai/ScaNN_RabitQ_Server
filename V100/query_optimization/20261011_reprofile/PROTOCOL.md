# 当前接纳版本再次 profiling（2026-10-11）

用户明确同意启动：LAION/SIFT 1M，单卡 V100，独立进程严格串行；独立 query 前1000/10000，cosine 精确GT，k=10。每组历史 Recall≥.90/.95/.98 最快点的 top_c，共12个配置，每点原版/当前接纳版对照。固定索引并核对P0七张量指纹，不新增搜索预算、不重测baseline。

接纳配置：LAION1000 v3 q32/D128/context；LAION10000 v5 q64/full-D/no context；SIFT两batch v3 q64/full-D/context。

正式QPS采用预处理均值＋pipeline均值，预热2次＋3×3；包括任务准备、输出初始化、扫描和最终top-k。排除IO/初始H2D/GT/JIT/build/D2H，静态context准备单列为build/load。各版本ID/分数及Recall须一致，分阶段重放与生产调用逐位核对。计时波动>8%时反序复测并合并全部组。

另外记录连续调用墙钟、无插桩分阶段墙钟、9次CUDA event、单次CUPTI trace、接纳kernel内部clock64诊断与候选/分块利用率。Event包含主机发射间隙，插桩周期含等待，均不作为正式QPS。硬件计数器优先检查工具与权限，对四组≥.95代表点的相同扫描输入单独采集；无硬件数据的结论明确限制。

GPU6运行前和每个点核查独占，5秒采样。仅诊断脚本变动，生产代码和历史图表保留。输出PNG，不新增完整QPS曲线（仅三个分析预算）。
