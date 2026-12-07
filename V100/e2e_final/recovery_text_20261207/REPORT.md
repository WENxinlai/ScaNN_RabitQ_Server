# 容量修复后恢复与文本扩展进度（2026-12-07）

## 完成：LAION/GIST四条构建链路

均完成1次预热构建、3次正式构建，固定第一份索引测13档top_c正反序各2warm+3×3；共六条batch曲线，78个汇总点、156条方向测量。包含tc2000等价未融合回退，其余tc≤1024使用fused；每方向Recall一致，三次构建审计通过。

以下为已确认参数网格中达到固定Recall门槛的最快实测配置（不插值）：

|数据集|batch|方法|top_c|Recall@10|QPS|
|---|---:|---|---:|---:|---:|
|LAION|1000|Ours|24|0.95620|360,963|
|LAION|10000|Ours|24|0.95677|772,666|
|LAION|1000|E-means + STPQ|48|0.95510|288,410|
|LAION|10000|E-means + STPQ|48|0.95602|504,261|
|GIST|1000|Ours|48|0.90560|395,381|
|GIST|1000|E-means + STPQ|64|0.91970|332,572|

同门槛最快已测Full FP16配置，LAION两个batch为267,214/547,201 QPS，GIST为101,463 QPS；Ours对应1.351×/1.412×/3.897×。各方法实际Recall不同，完整点与参数见原始RESULT和TARGET_QPS，不把离散门槛对照称作完全相同Recall。

Ours完整建库：LAION4.1645±0.0240s，GIST7.3385±0.0226s；常驻查询张量按存储去重749.23/1130.46MiB。其他方法汇总见stage2_local/REPORT.md。

数据路径：
- `../stage2_local/query/{LAION,GIST}/{ours,emeans}/RESULT.json`
- `../stage2_local/setup/RECOVERY_COMPLETENESS.json`
- `../stage2_local/QPS_RECALL.png`、`REPORT.md`、`SPEEDUPS.csv`
- 旧失败partial/旧图：`../stage2_local/attempts/pre_recovery_20261207/`

## 正在执行：文本2A/2B

后台GPU6，启动器`baseline/stpq/final_e2e/recovery_queue.py`；状态见本目录STATUS.json，文本内部进度见`../stage2_text/QUEUE_STATUS.json`。
Cohere/OpenAI的1M base、10K独立test和精确GT已复核，直接链接阶段一输入，冻结配置192/128/local32及256/64/local32。

初次cuVS smoke因适配器漏导入DIMS失败，修复后重新验证。该接入错误发生在正式数据测量前，失败记录归档stage2_text/setup/attempts/missing_dims_import，不作为算法正确性失败结论。首队列279520替换为286355；原四条完成结果复用。

OpenAI1536D旧ScaNN+RaBitQ full-D扫描超出已有1024D接口及V100共享内存容量，明确记录unsupported_dimension。其余方法继续评测，尚未形成完整文本QPS结论。

最终自动生成`../five_dataset_summary/`，SOURCES.json保留每份RESULT的来源。新实验不改根目录生产文件。

补充接入复核：OpenAI CAGRA最低预算在1536D随机smoke上Recall=.8125；已授权网格高预算(1024,auto,4)复核Recall=1.0，ID有效。前一次失败属于最低搜索预算未达smoke阈值，正式90点网格不变，已解除正式任务skip标记。GPU7仅承担本次合成数据正确性检查，其计时不进入正式图表；百万正式评测仍在GPU6串行。十项文本原生基线接入检查均已通过。
