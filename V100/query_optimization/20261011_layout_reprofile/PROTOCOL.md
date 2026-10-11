# LAION 当前接纳版重新 profiling

用户于 2026-10-11 明确批准本轮网格。仅 LAION 1M×512，单张空闲 V100，固定同一 P0 索引；独立 query 前 1000/10000、cosine 精确 GT、k=10。

- batch1000：top_c=77/176/512，以及既有回退点43/64。每点 reference 对比当前 v3 q32/D128＋context。
- batch10000：top_c=79/180/512，reference 对比当前 v6 q32 alias，无context。
- batch1000 的43/64/176另测未接纳 v6 q32 alias＋context，用于定位回退。共19条记录；不据此替换整条正式曲线。
- 正式计时预热2次＋3×3，沿用原manual口径：query预处理均值＋pipeline均值。包含任务准备、扫描及最终GPU top-k；不含读取/初始传输/回传/GT/JIT/build。另存完整连续生产调用墙钟。
- 单独采集9次CUDA event分段、1份CUPTI trace及扫描内部clock64周期。插桩数值不计正式QPS。所有ID/分数/Recall须与原版一致。
- 静态context准备成本归build/load，单列。本次构建一次固定索引，不是三次正式build benchmark。
- 硬件计数器4组：B10000/c180/v6；B1000/c176/v3；B1000/c43/v3及v6。预热后的独立扫描，nvprof多pass replay，不用于QPS。输入快照仅存/tmp，不提交。
- 计时组波动超过8%或候选回退时反序复核，保留并合并所有计时组。独占检查及GPU进程采样。
- 不修改kernel、不重测CAGRA、不扩SIFT/T2I。结果用于下一轮优化排序，不能作为同场超过CAGRA的证据。

入口：`bash baseline/run_query_layout_reprofile.sh 5`。禁止覆盖已有输出；历史报告/图保留。
