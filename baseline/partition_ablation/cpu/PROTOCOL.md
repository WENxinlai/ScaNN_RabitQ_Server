# 官方 ScaNN CPU 分区质量实验

2026-12-01 用户已确认正式网格。目的：隔离分区与路由质量，为算法选择提供依据；本轮不比较 CPU QPS。

## 输入与方法

T2I 1M×200、归一化FP32、独立query前1000/10000，使用GPU首轮相同文件和cosine精确GT，校验SHA256。K2000、全量base-only训练、seed100、最多100轮、8逻辑核，独立进程串行，每配置训练一次。保留官方原生初始化与停止、最小簇策略，不能声称与GPU相同初始中心。

ScaNN 1.4.2：普通、球面、普通分区＋官方AVQ。AVQ权重η=.1²×199/(1−.1²)=2.010101，对应归一化输入时本项目T=.1；官方API的avq并非T。关闭AH、SOAR、中心量化、精排；score_brute_force(False)保存FP32数据。

原批准的greedy-balanced在小规模2048×32/K8检查即触发Unsupported partition_assignment_type并终止。保存BALANCED_UNSUPPORTED.log，不运行百万任务，不以其他库替换。其余三种配置继续已批准范围。配置枚举存在不代表安装版支持执行。

## 质量评测

导出serialized_partitioner.pb中心及datapoint_to_token.npy实际数据库标签，通过leaf_id对应，保留原生分配。统一FP32内积选簇，沿用GPU首轮25档top_c。统计候选覆盖率@10、平均/p95扫描向量数、候选内FP32最终Recall@10。所有原始点保留。

质量oracle在CPU计算query与全库FP32内积，保存最高1024个ID。若一个候选集合内至少有10个这些ID，前10个即是该候选集合的精确FP32 top10；不足则对完整候选集合重算。这个截断不作为近似搜索，不改变评测候选。oracle由三方法共享且不计入准备时间，文件保存输入hash。结果与已有cosine GT比较；并列分数可能带来ID差异，coverage与recall差值保留。每预算完整neighbors保存在忽略cache目录。

SMOKE.json使用2048×32、K8、19个独立query、搜索2/8簇验证官方FP32查询与导出分区的自行精确搜索一致，含分数检查。正式CPU与GPU首轮FP16路由精度不同，分列展示。

## 时间与产物

准备时间：归一化FP32输入已在CPU→官方create_searcher完成。包括分区训练/样本分配/FP32搜索器准备，排除IO/导入/导出/质量审计；不称纯聚类耗时。单次观察值，不用于稳定性能结论。

环境：/home/lwx/.conda/envs/cuvs_env；LD_LIBRARY_PATH使用其lib，OPENBLAS_NUM_THREADS=8、OMP_NUM_THREADS=8，进程亲和限制8逻辑核；本轮不使用GPU。

结果：V100/partition_ablation/20261201_cpu_t2i_v1/；分区/完整索引/邻居：.cache/partition_ablation/20261201_cpu_t2i_v1/（不上传）。入口run.py；后台queue.py；summary.py输出PNG、REPORT.md、ALL_POINTS.json。PROGRESS.json记录队列状态。

## 解释

官方AVQ对已有分区执行中心处理；本项目采用分配—更新交替各向异性训练，二者不能等同。普通/AVQ最终标签差异及配置保留，用来检查是否共享底层分区；标签相同不能单独证明初始中心相同。单seed结果只支持当前配置结论。

官方源码依据：
- https://github.com/google-research/google-research/blob/master/scann/scann/scann_ops/py/scann_builder.py
- https://github.com/google-research/google-research/blob/master/scann/scann/partitioning/anisotropic.cc
- https://github.com/google-research/google-research/blob/master/scann/scann/trees/kmeans_tree/kmeans_tree_node.h
实际运行以安装版及SMOKE记录为准，不把master功能推定为wheel已支持。
