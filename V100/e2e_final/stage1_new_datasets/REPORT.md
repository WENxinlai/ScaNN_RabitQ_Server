# 高维同分布文本阶段1：离线定参

固定球面分区，全维FP16为同候选基线。delta为基线Recall减最终Recall；0.003=0.3个百分点。
下表为验证集选择后冻结配置的独立测试结果。未完成的任务不作结论。理论维度比与存储字节为模型值，不代表实测CUDA加速或进程峰值。

| 数据集 | 状态 | D′ / R / local_k | 最差验证delta(pp) | 最差测试delta(pp) | 理论D/D′ |
|---|---|---|---:|---:|---:|
| COHERE | GO | 192 / 128 / 32 | 0.0530 | 0.0590 | 4.00 |
| OPENAI | GO | 256 / 64 / 32 | 0.1200 | 0.0530 | 6.00 |

每数据集 DATA_MANIFEST.json 记录下载来源、文件指纹和无交集划分；MANIFEST.json 记录代码与输入锁定；
VALIDATION.csv/TEST.csv 保存全部原始质量点，SELECTION.json 记录冻结选择；PARTITION.json/PCA.json 记录一次准备成本。
所有训练仅使用base；从源文件前缀随机拆分，不能代表整份源语料的全局随机抽样。
主网格128行/数据集；候选覆盖率为精确GT top10进入全局TopR的比例，绝对Recall≥.95另列。
8-bit尾码按32维分组，尺度FP16；FP16扫描和精排均采用FP32累加。无外部baseline、无新QPS实验。
