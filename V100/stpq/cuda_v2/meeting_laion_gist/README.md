# LAION/GIST CUDA v2 组会图

图：QPS_RECALL_LAION_GIST.png。仅重新呈现已完成测量，不运行新的GPU实验，原QPS_RECALL.png保留。移除SIFT和v1；v2标为STPQ，FP16标为No quantization，GIST额外保留No quantization (K-tiled)，RaBitQ为自有TCR实现。

## 这组实验测什么

固定同一份普通GPU KMeans分区，仅更换向量表示和查询链路。LAION990448图像base＋严格隔离10K图像query，batch1000/10000；GIST1M×960，独立1K query。两者K2000、seed100、100K base训练样本、20轮；统一归一化cosine精确Top10 GT。它是表示/查询的消融，不是当前阶段二球面分区全系统结果，也不是语义去重标记评测。

每种方法扫描top_c=16/24/32/48/64/96/128。LAION STPQ head256/R128/local32，GIST head160/R64/local16。每条曲线的LOCAL_K/R依据该方法达到目标Recall（LAION .95/GIST .90）最快的实测点选择，随后固定配置展示7档top_c，不跨配置拼接；这属于本轮网格选择，不声称独立验证集选参。

单卡V100、串行。GPU FP32 query到GPU Top10输出，包含预处理、选簇、路由、动态分配、扫描、归并和精排；不含IO、初始传输/回传、GT、JIT或建索引。每配置预热2次，3组各连续3次调用并同步计时；正反序各测一轮，平均两轮耗时后QPS=batch/耗时。候选与质量审计和CUDA event诊断独立于正式QPS。

图来自LAION/POINTS.csv和GIST/POINTS.csv原始正反序记录；SOURCES.json记录hash，PLOT_POINTS.csv保存全部绘图点（视窗外点也保存），SELECTED_TARGETS.csv保存选定目标点。不插值、不平滑，纵轴为log；横轴显示.85–1.0。

## 达到相同Recall门槛的结果

|数据集|batch|No quantization QPS|STPQ QPS|STPQ加速比|
|---|---:|---:|---:|---:|
|LAION|1000|183052|265677|1.451×|
|LAION|10000|306228|475270|1.552×|
|GIST|1000|63953（K-tiled）|305728|4.781×|

实际Recall分别为LAION .95540/.95150、.95756/.95241；GIST .91910/.91690（FP16/STPQ）。这是共同门槛下的实测点对比，不能称为完全相同Recall的插值比值。GIST未调优FP16为40402 QPS，主结论采用更强的K-tiled对照。

复现：`/home/lwx/.conda/envs/TCR/bin/python draw/draw_stpq_cuda_v2_meeting.py`
