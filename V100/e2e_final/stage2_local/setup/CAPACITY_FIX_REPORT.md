# 容量修复与显存审计（2026-12-07）

48组归并精排测试全部通过：tc32/64/128/256/512/1024，local16/R64及local32/R128，512/768/960/1536D。包含并列、无效填充、不足R、debug开关；候选和最终Top10的ID与FP32分数逐位一致。tc1025拒绝。4组真实routing高维扫描检查通过（head192/256、Full768/1536）：Top10 ID一致，分数误差<1e-5。详见MERGE_CAPACITY_CORRECTNESS.json。

共享内存为2048+16tc字节：tc128为4096，与旧版相同；tc1024为18432。fused40寄存器、0 spill；此次仅正确性，QPS等待后续正式复测。

CAGRA26.2 dataset公开视图与输入GPU原向量共享地址，图度32。128/512/768/960/1536D小规模审计均通过。显式使用DLPack元素步长换算存储跨度；新运行按dataset/graph存储区间去重统计，allocator元数据另列。

|数据集|原RMM索引差分MiB|补计FP32原向量MiB|重建总常驻MiB|
|---|---:|---:|---:|
|SIFT|122.070|488.281|610.352|
|LAION|120.904|1934.469|2055.373|
|GIST|122.070|3662.109|3784.180|

旧百万运行没有保存dataset地址，因此表中总量标记为依据同版本别名审计和原RMM记录的重建值，不声称重新测得百万指针。原RESULT、BUILDS不改，汇总程序叠加CAGRA_MEMORY_CORRECTION.json。旧报告/内存图保留attempts/pre_capacity_fix_accounting/。本配置原向量用于图搜索距离计算，并无另加的独立精排阶段。

步骤2/3待FINAL_STAGE2_RECOVERY_TEXT_PROTOCOL.md网格确认，特别是旧top_c2000与新fused上限1024的处理方式。4条STPQ缺失链路尚未补完，本次没有生成新吞吐结果。
