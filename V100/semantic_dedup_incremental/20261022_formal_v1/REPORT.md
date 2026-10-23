# 固定历史库增量阈值去重：正式评测

同一V100串行，固定历史1M；主时间为主存规范化FP32 Q到主存完整删除标记，每配置2预热+5次完整重算。
图和表使用删除决策的重复召回率，不是ANN Recall@10。所有结果均保留，未达到目标不外推。

## 数据与验证

tau固定LAION .35、T2I .55、SIFT .95；NeMo计算batch分别1024/4096/1024，官方流程与排序保持不变。
LAION/T2I使用用户确认的现有跨模态base/query；SIFT是向量系统测试。这些阈值标签不等于人工语义重复。
LAION独立候选池990448条精确批内去重后1739条，10000档不可用。T2I三档、SIFT100/1000可用。
所有拒绝witness和保留样本对均做FP64核验；每条评测Q参考穷举完整S，阈值附近完整S FP64复核。
FLAGS_AUDIT.csv逐次从落盘删除标记重新核算计数和指标；官方Q覆盖及原向量得分检查通过，Ours各batch/top_c与reference输出一致。

## 目标质量下最快实测配置

要求5次测量均满足目标召回和99.9%精确率，以完整请求中位数选最快配置；以下质量为各次最小值。
|数据|Q|目标召回|方法|状态|参数|实际召回|精确率|中位数秒|QPS|
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
|LAION|100|90%|ours|reached|16|0.962264|1|0.00193802|51599.1|
|LAION|100|90%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|LAION|100|95%|ours|reached|16|0.962264|1|0.00193802|51599.1|
|LAION|100|95%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|LAION|100|99%|ours|not_reached|—|N/A|N/A|N/A|N/A|
|LAION|100|99%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|LAION|1000|90%|ours|reached|32|0.931393|1|0.00436024|229345|
|LAION|1000|90%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|LAION|1000|95%|ours|reached|64|0.962578|1|0.00547243|182734|
|LAION|1000|95%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|LAION|1000|99%|ours|not_reached|—|N/A|N/A|N/A|N/A|
|LAION|1000|99%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|LAION|10000|90%|ours|insufficient_samples|—|N/A|N/A|N/A|N/A|
|LAION|10000|90%|nemo|insufficient_samples|—|N/A|N/A|N/A|N/A|
|LAION|10000|95%|ours|insufficient_samples|—|N/A|N/A|N/A|N/A|
|LAION|10000|95%|nemo|insufficient_samples|—|N/A|N/A|N/A|N/A|
|LAION|10000|99%|ours|insufficient_samples|—|N/A|N/A|N/A|N/A|
|LAION|10000|99%|nemo|insufficient_samples|—|N/A|N/A|N/A|N/A|
|T2I|100|90%|ours|reached|4|0.90625|1|0.00134982|74083.7|
|T2I|100|90%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|T2I|100|95%|ours|reached|8|0.96875|1|0.00169944|58842.9|
|T2I|100|95%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|T2I|100|99%|ours|reached|32|1|1|0.00227012|44050.4|
|T2I|100|99%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|T2I|1000|90%|ours|reached|4|0.923372|1|0.00250622|399008|
|T2I|1000|90%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|T2I|1000|95%|ours|reached|8|0.965517|1|0.00293597|340603|
|T2I|1000|95%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|T2I|1000|99%|ours|reached|16|0.996169|1|0.00306586|326173|
|T2I|1000|99%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|T2I|10000|90%|ours|reached|8|0.938969|1|0.0067981|1.471e+06|
|T2I|10000|90%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|T2I|10000|95%|ours|reached|16|0.971569|1|0.0086712|1.15324e+06|
|T2I|10000|95%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|T2I|10000|99%|ours|reached|64|0.996967|1|0.0195287|512066|
|T2I|10000|99%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|SIFT|100|90%|ours|reached|16|1|1|0.00119106|83959.2|
|SIFT|100|90%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|SIFT|100|95%|ours|reached|16|1|1|0.00119106|83959.2|
|SIFT|100|95%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|SIFT|100|99%|ours|reached|16|1|1|0.00119106|83959.2|
|SIFT|100|99%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|SIFT|1000|90%|ours|reached|4|0.906977|1|0.00156068|640748|
|SIFT|1000|90%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|SIFT|1000|95%|ours|reached|8|0.95814|1|0.00165262|605099|
|SIFT|1000|95%|nemo|not_reached|—|N/A|N/A|N/A|N/A|
|SIFT|1000|99%|ours|reached|32|0.995349|1|0.00185828|538132|
|SIFT|1000|99%|nemo|not_reached|—|N/A|N/A|N/A|N/A|

## 计时与累计成本说明

CONFIGURATIONS.csv保存全部配置中位数、IQR、质量范围和QPS；逐次原始时间/TP/FP/FN/TN在各方法RESULTS.json，预热也保留。
TIME_RECALL.png / QPS_RECALL.png只画配置汇总与IQR；不满足精确率门槛或精确率N/A的点用叉号单列。
INITIAL_COST.json分别记录Ours初建、主存读取、原向量/索引上传、静态context、额外序列化与重载校验；NeMo记录首次历史持久化和Ray初始化。
CUMULATIVE_COST.csv为初始准备加连续1至5次实测请求时间。这里重复处理同一个固定Q，是请求累计计费；不声称已测不同到达批次。
Ours fresh_start包括读取、初始导入/JIT/上传、建索引、context；额外保存/重载校验是独立费用，不重复计入fresh_start。
每批NeMo包括必要输入组织、读取完整S、重聚类、排序、官方pairwise、阈值识别与结果读取；没有用cross-only GEMM代替。
双方每配置预热排除在正式请求统计外；使用自然暖文件缓存。阶段诊断另跑，不能替代主时间。
同batch两法质量目标都达到时TARGETS.csv才给耗时比；未达到目标不生成推算加速比。

## 产物与局限

LOCK.json、数据/源码SHA、环境校准记录、参考标签、每次删除标记、官方Q得分和GPU采样均可追溯；大向量和索引仅在忽略缓存。
仅代表本机、冻结阈值、现有参数网格与固定查询前缀；小batch正例数量有限，99.9%是实测门槛，不是总体精确率置信保证。
不同batch使用嵌套查询前缀，不能将曲线差异全部归因于batch大小。

## 用户授权的并行验证记录

期间在GPU1另行执行了Ours提前验证，产物位于 `V100/semantic_dedup_incremental/20261022_ours_parallel_v1`。主图仍只使用本目录GPU0双方结果。
并行验证与主实验共享主机CPU和文件系统；开始/结束时间记录在PROVENANCE.json，不能宣称整个测量期间主机上没有其他计算。

## 中断恢复记录

原队列中断后按原协议在GPU0恢复，证据及不完整配置位于 `V100/semantic_dedup_incremental/20261023_recovery_v1`。完整配置保留，不完整配置重新预热并测量。
恢复启动成本另存对应RESULTS.json的resumptions/recovery_preparation，不混入请求计时；原始初始成本表保留。跨重启测量可能受主机状态变化影响。
