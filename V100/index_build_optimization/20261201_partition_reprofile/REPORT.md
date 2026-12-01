# T2I完整分区重新profiling

## 正式结果

同卡同输入/初始中心，三方法各3次；包含完整分区与倒排整理，无量化和查询。

|方法|三次秒|均值±SD秒|峰值GiB|轮数|
|---|---|---:|---:|---|
|KMeans|8.406 / 8.509 / 8.504|8.473 ± 0.058|0.863|[100, 100, 100]|
|Spherical|8.484 / 8.532 / 8.514|8.510 ± 0.024|0.862|[100, 100, 100]|
|Anisotropic 256|10.527 / 10.465 / 10.475|10.489 ± 0.033|8.967|[100, 100, 100]|

## 独立100轮阶段事件统计

事件跨度包含主机提交间隙及插桩影响；不是正式时间的可加拆分。host/event不相加，父子作用域不相加。

|阶段|普通秒|球面秒|各向异性秒|
|---|---:|---:|---:|
|initialization|0.0015|0.0017|0.0026|
|assignment|8.0929|8.1051|8.4092|
|center_clone|0.0009|0.0009|0.0011|
|update|0.3045|0.3053|5.9093|
|convergence|0.0085|0.0085|0.0145|
|final_assignment|0.0809|0.0818|0.0573|
|inverted_lists|0.0197|0.0199|0.0007|

## 当前版细分阶段

下列仅列子作用域，不重复列assignment/update父作用域。尚未归因的间隙不直接称作Python开销。

|子阶段|事件累计ms|主机累计ms|调用次数|
|---|---:|---:|---:|
|assignment_mm|4532.828|1676.092|24745|
|assignment_losses|2770.298|1259.910|24745|
|gather_weight|1578.078|1252.802|17710|
|batch_metadata|1236.879|1082.759|10854|
|assignment_argmin|983.602|28.719|404|
|first_order|578.083|464.896|7590|
|cholesky|521.203|116.843|649|
|gram_bmm|325.558|193.629|2530|
|triangular_solve|259.121|713.450|649|
|stat_writeback|147.309|91.226|2530|
|grouping|85.515|76.014|500|
|system_prepare|82.872|31.829|649|
|grouping_host|53.223|48.296|300|
|assignment_metadata|39.604|37.489|405|
|center_scatter|38.125|27.824|649|
|solve_metadata|30.626|26.975|649|
|status_transfer|14.215|12.174|100|
|fallback|9.841|8.285|100|

## 证据与边界

- 当前版全部正式/诊断/trace输出与上一轮b256_0中心、标签、倒排、计数、逐轮位移hash一致。
- 普通/球面FP32原子累加跨次差异见各JSON variation_vs_repeat0；不据其hash不同判失败。
- CUPTI采样独立于事件轨迹，六个代表轮的实际kernel按最内层作用域归因，每个计一次，无丢失launch correlation。
- 输入/源代码/同卡监测见FINAL_AUDIT和SOURCE_LOCK；完整中心标签及trace保存在.cache/center_update_profile/20261201_partition_reprofile/。
- 完整阶段数值见SUMMARY.json，解释与下一步优先级见INTERPRETATION.md。
