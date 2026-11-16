# LAION现有配置阶段诊断

S900K/Q10K/tau.85；SemHash skip exact/M4/ef64；NeMo cached S/K64/B1024。复用正式保存的索引，CPU0–7，GPU0空闲后运行。每方法2预热、5次未插桩控制与5次插桩交错；逐轮flags/分数/witness一致性核验，诊断不替换正式QPS。

CPU exclusive_wall列按嵌套区间扣除子项；inclusive列含子项，不可跨层相加。GPU cuda_stream列为独立CUDA event区间，含发射空隙，不能与CPU墙钟相加；NeMo另有CUPTI trace和operator self_device时间。CPU墙钟中的D2H等待可包含前面异步GPU计算。

主机有其他任务并发，CPU/内存带宽可能争用；GPU0仅在无其他compute进程时启动。未插桩控制与历史正式时间的差异不能归因于插桩；插桩扰动用本轮交错控制比较。

## semhash

控制中位 2329.405 ms；插桩中位 2544.807 ms；比值 1.092。

|阶段|调用数|exclusive墙钟ms|inclusive墙钟ms|GPU stream ms|
|---|---:|---:|---:|---:|
|backend_result_arrays|2|5.103|1190.899|N/A|
|candidate_pipeline|1|19.524|1265.912|N/A|
|duplicate_record_creation|4527|18.820|18.820|N/A|
|fp32_gather_normalize_dot|10000|1076.436|1076.436|N/A|
|query_vector_fetch|1|28.610|28.610|N/A|
|record_validation|1|1.403|1.403|N/A|
|request_remainder|1|6.269|2545.251|N/A|
|result_container|1|0.008|0.008|N/A|
|result_to_strings|1|15.303|15.303|N/A|
|semhash_api|1|104.474|2539.225|N/A|
|threshold_filter|2|50.195|1247.228|N/A|
|usearch_k100|1|769.085|769.085|N/A|
|usearch_k1000|1|394.697|394.697|N/A|

计数：`{"search_k100_calls": 1, "search_k100_queries": 10000, "search_k1000_calls": 1, "search_k1000_queries": 1189, "fp32_candidate_total": 647292, "queries_with_candidates": 4527, "max_candidates": 1000}`

## nemo

控制中位 2337.894 ms；插桩中位 2374.375 ms；比值 1.016。

|阶段|调用数|exclusive墙钟ms|inclusive墙钟ms|GPU stream ms|
|---|---:|---:|---:|---:|
|Q_mask|921|25.020|25.020|4.444159923121333|
|cpu_assembly|192|517.243|517.243|0.0|
|cpu_witness_and_flags|129|1.664|1.664|0.0|
|indices_D2H_wait|64|2.611|2.611|0.0|
|matmul|921|32.512|32.512|1084.8819204419851|
|max_reduction|921|28.809|28.809|145.23084783088416|
|native_pairwise|64|194.825|727.715|0.0|
|output_allocation|128|3.532|3.532|5.474208001047373|
|request_remainder|1|6.334|2374.512|0.0|
|routing|1|7.023|7.023|7.071072101593018|
|scores_D2H_wait|64|1112.204|1112.204|0.0|
|triangular_copy|921|16.493|16.493|175.43782393727452|
|vectors_H2D|64|393.039|393.039|395.1671984195709|
|write_reduction|1842|33.690|33.690|8.1407999121584|

计数：`{}`

## Ours历史诊断

`V100/similarity_join_analysis/20261023_stage_v1/REPORT.md`及STAGE_TIMES.csv已有阶段拆分/CUPTI。scan wrapper含输出分配初始化、tile准备、融合评分与局部top10；CUPTI扫描项只包含kernel_query_tiles，kernel内部仍融合多个操作。该历史诊断为SIFT/T2I ANN查询，排除H2D/D2H及当前去重FP32复算，不能直接当作LAION本轮去重阶段占比。
