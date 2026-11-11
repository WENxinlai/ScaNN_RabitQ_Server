# SIFT 四方法固定历史增量查重结果

全部66配置、462次含预热结果完成；仅使用本轮同一份原始Q，不包含旧外推点。
QPS为实际Q除以完整主存到主存批时间；原始FP32向量、tau=.95、精确率门槛99.9%。
SemHash官方CPU/USearch复用索引；SemDeDup/NeMo按披露补丁屏蔽Q–Q删除依据，原全簇计算保留。

|方法|Q|召回目标|状态|参数|实际最小召回|QPS|
|---|---:|---:|---|---:|---:|---:|
|ours|100|90%|reached|8|0.9722222222222222|95706.42118098389|
|semhash|100|90%|reached|128|1.0|30.589166230856115|
|semdedup|100|90%|not_reached|None|None|None|
|nemo|100|90%|not_reached|None|None|None|
|ours|100|95%|reached|8|0.9722222222222222|95706.42118098389|
|semhash|100|95%|reached|128|1.0|30.589166230856115|
|semdedup|100|95%|not_reached|None|None|None|
|nemo|100|95%|not_reached|None|None|None|
|ours|100|99%|reached|16|1.0|90544.114102896|
|semhash|100|99%|reached|128|1.0|30.589166230856115|
|semdedup|100|99%|not_reached|None|None|None|
|nemo|100|99%|not_reached|None|None|None|
|ours|1000|90%|reached|4|0.9125|655915.3451952594|
|semhash|1000|90%|reached|128|1.0|288.74902626832494|
|semdedup|1000|90%|not_reached|None|None|None|
|nemo|1000|90%|not_reached|None|None|None|
|ours|1000|95%|reached|8|0.9583333333333334|616985.3622879083|
|semhash|1000|95%|reached|128|1.0|288.74902626832494|
|semdedup|1000|95%|not_reached|None|None|None|
|nemo|1000|95%|not_reached|None|None|None|
|ours|1000|99%|reached|32|0.9958333333333333|537712.4656157177|
|semhash|1000|99%|reached|128|1.0|288.74902626832494|
|semdedup|1000|99%|not_reached|None|None|None|
|nemo|1000|99%|not_reached|None|None|None|
|ours|10000|90%|reached|4|0.9191806331471136|2528907.2914663805|
|semhash|10000|90%|reached|64|0.9996275605214152|2246.4827845601567|
|semdedup|10000|90%|not_reached|None|None|None|
|nemo|10000|90%|not_reached|None|None|None|
|ours|10000|95%|reached|8|0.9657355679702049|2271602.8042370025|
|semhash|10000|95%|reached|64|0.9996275605214152|2246.4827845601567|
|semdedup|10000|95%|not_reached|None|None|None|
|nemo|10000|95%|not_reached|None|None|None|
|ours|10000|99%|reached|32|0.9977653631284916|1333089.2874697568|
|semhash|10000|99%|reached|64|0.9996275605214152|2246.4827845601567|
|semdedup|10000|99%|not_reached|None|None|None|
|nemo|10000|99%|not_reached|None|None|None|

构建/静态准备见INITIAL_PREPARATION，内存和单次初始成本见MEMORY_COST，累计成本见CUMULATIVE_COST。
CPU RSS含进程树共享页重复计数，CPU/GPU采样都可漏瞬时峰值；它们是全流程进程级观察值，不代表精确分配器峰值或独占物理内存。
SIFT为向量系统评测，结果不外推文本/图片语义重复质量；参考为完整S阈值匹配，非ANN Recall@10。
