# P1-A：等显存三段式 STPQ CUDA v3

COHERE 1M×768D / 10K queries；GIST 1M×960D / 1K queries。固定原生 cuVS K=2000 分区与 P0.6b 入选表示。代码仅在 tri_tier_v3，新测量仅在本目录；生产、旧 CUDA/cuVS 与历史结果不修改。

## 实际常驻显存与精度门槛

| 数据集 | v3 MiB | cuVS 8-bit MiB | P0.6b Recall | v3 Recall | 偏差 pp | 最终内核模式 |
|---|---:|---:|---:|---:|---:|---|
| COHERE | 763.435 | 771.110 | 0.966540 | 0.966510 | -0.003 | FP16 beta_delta |
| GIST | 934.003 | 956.936 | 0.912300 | 0.912300 | 0.000 | direct cancellation + FP32 head-query correction |

常驻按 GPU 张量实际 storage 指针去重计字节，完整计入码字、scale、两 FP16 β、中心、P′、IDs/offsets/零向量映射。输入查询、临时路由/候选与审计工作区不计入索引。

## 主预算点的完整查询比较

| 数据集 | 方法 | top_c | Recall@10 | QPS | v3 / 该方法 | 数据来源 |
|---|---|---:|---:|---:|---:|---|
| COHERE | Ours v3 (Equal-storage STPQ) | 96 | 0.966510 | 338241.59 | 1.000× | current_run |
| COHERE | cuVS IVF-RaBitQ (individual) | 96 | 0.967155 | 45632.22 | 7.412× | archived_reaggregated |
| COHERE | STPQ v2 (Frozen) | 96 | 0.962020 | 360643.51 | 0.938× | archived_reaggregated |
| COHERE | Cluster-Centric Full FP16 | 96 | 0.967160 | 140043.84 | 2.415× | archived_reaggregated |
| GIST | Ours v3 (Equal-storage STPQ) | 64 | 0.912300 | 331620.52 | 1.000× | current_run |
| GIST | cuVS IVF-RaBitQ (individual) | 64 | 0.911050 | 41150.38 | 8.059× | archived_reaggregated |
| GIST | STPQ v2 (Frozen) | 64 | 0.911700 | 365814.59 | 0.907× | archived_reaggregated |
| GIST | Cluster-Centric Full FP16 | 64 | 0.913900 | 102862.98 | 3.224× | archived_reaggregated |

COHERE 旧 STPQ v2 常驻 969.428 MiB，v3 为 763.435 MiB，减少 21.25%。
GIST 旧 STPQ v2 常驻 1138.087 MiB，v3 为 934.003 MiB，减少 17.93%。

## 固定 Recall 门槛的最快实测点

| 数据集 | 门槛 | 方法 | top_c | 实际 Recall | QPS | v3 / 该方法 |
|---|---:|---|---:|---:|---:|---:|
| COHERE | 0.95 | Ours v3 (Equal-storage STPQ) | 96 | 0.966510 | 338241.59 | 1.000× |
| COHERE | 0.95 | STPQ v2 (Frozen) | 96 | 0.962020 | 360643.51 | 0.938× |
| COHERE | 0.95 | Cluster-Centric Full FP16 | 96 | 0.967160 | 140043.84 | 2.415× |
| COHERE | 0.95 | cuVS IVF-RaBitQ (individual) | 96 | 0.967155 | 45632.22 | 7.412× |
| GIST | 0.90 | Ours v3 (Equal-storage STPQ) | 64 | 0.912300 | 331620.52 | 1.000× |
| GIST | 0.90 | STPQ v2 (Frozen) | 64 | 0.911700 | 365814.59 | 0.907× |
| GIST | 0.90 | Cluster-Centric Full FP16 | 64 | 0.913900 | 102862.98 | 3.224× |
| GIST | 0.90 | cuVS IVF-RaBitQ (individual) | 64 | 0.911050 | 41150.38 | 8.059× |

以上比率为相同主预算或相同 Recall 门槛下的实测点比较，各方法实际 Recall 不完全相等；无插值。旧三条曲线是历史运行的原始 6 组时间重新取中位数，不是本次同机交错重跑；跨时间运行波动未消除。

## 分阶段耗时（主点，独立 CUDA events）

| 数据集 | 阶段 | 中位数 ms | 阶段占比 % |
|---|---|---:|---:|
| COHERE | preprocess | 0.914432 | 3.09 |
| COHERE | coarse | 3.712000 | 12.56 |
| COHERE | routing | 0.224256 | 0.76 |
| COHERE | stage1 | 19.399679 | 65.66 |
| COHERE | merge_rerank | 5.296128 | 17.92 |
| GIST | preprocess | 0.183296 | 6.04 |
| GIST | coarse | 0.537600 | 17.72 |
| GIST | routing | 0.038912 | 1.28 |
| GIST | stage1 | 1.664000 | 54.86 |
| GIST | merge_rerank | 0.609280 | 20.09 |

COHERE Stage1 β on/off：19.399679/18.499584 ms，差 0.900095 ms；差值占 β-on 分阶段中位数之和 3.05%。

GIST Stage1 β on/off：1.664000/1.559552 ms，差 0.104448 ms；差值占 β-on 分阶段中位数之和 3.44%。

阶段占比以各阶段中位数之和归一化；它不同于完整 wall-clock QPS。merge_rerank 包含三段精排、最终选择及统一零向量/ID处理。β off 仅用于 Stage1 时间差诊断，其候选选择会变化，因此差值含选择路径和计时波动，不是纯 β load/add 指令成本；off 精排输出不作质量结论。

## β 抵消和头部精度审计

| 数据集 | 模式 | Recall | 相对离线 pp | FP32公式最大分数误差 |
|---|---|---:|---:|---:|
| COHERE | FP16 beta_delta | 0.966510 | -0.003 | 1.192093e-07 |
| COHERE | direct FP16 beta_total cancellation | 0.966530 | -0.001 | 1.192093e-07 |
| COHERE | direct cancellation + FP32 head-query correction | 0.966540 | 0.000 | 1.192093e-07 |
| GIST | FP16 beta_delta | 0.911900 | -0.040 | 1.192093e-07 |
| GIST | direct FP16 beta_total cancellation | 0.911900 | -0.040 | 1.192093e-07 |
| GIST | direct cancellation + FP32 head-query correction | 0.912300 | 0.000 | 5.960464e-08 |

COHERE FP16 β_delta 相比直接抵消的最大偏置误差 1.519918e-05，Top10集合变化 query 数 10。

GIST FP16 β_delta 相比直接抵消的最大偏置误差 7.092953e-06，Top10集合变化 query 数 0。

先测试用户指定 delta 公式；只有其偏差超过0.02 pp时，才启用已批准的 FP32头部查询补偿与两个 FP16 β直接抵消。补偿为 Σ(q_FP32−q_FP16)·head_FP16；所有方案保持两份 FP16 β的4B/vec存储。最终计时模式见表及 CORRECTNESS.json。

## 计时、核查与 P1-B

- 13档 top_c=4/8/16/24/32/48/64/96/128/256/512/1024/2000，R/local_k为128/32和64/16。tc2000在v3同一共享堆内处理（约32KiB动态共享内存），无静默换口径。
- GPU FP32 query→GPU原始Top10 IDs；含旋转、L2选簇、路由、WMMA、精排与输出/零向量处理。排除建库、JIT、I/O和初始传输。正反序各2warm+3组×3次同步wall-clock，取6组每调用均值的中位数。全部原始组保留。
- 两集分区、输入、PCA/旋转、码字、scale、beta与P0.6b来源逐项SHA-256；actual storage字节与历史库存完全对齐。归档baseline保持不变，没有使用polished。
- v3采用已核验的原坐标L2路由；cuVS归档基线保留原生旋转FP32 L2路由，历史边界差异见 fixed_cuvs_partition_ablation/ROUTING_AUDIT.csv。固定分区不意味着逐位相同的候选簇集合。
- FP32尾查询配合满256/16级半整数解码，禁用TF32和FP16降精度归约。小规模CUDA oracle测试、4-bit低高半字节、部分32-query tile、tc2000堆与无效候选检查通过。
- P1-B判断基于本轮两集显存/精度通过，以及目标门槛下是否快于历史cuVS；尚不能外推LAION的解码成本或速度。

建议进入 P1-B 的实现与验证阶段；不自动启动下一轮。

## 文件

- BENCH_RESULTS.csv、STAGE_BREAKDOWN.csv、MAIN_POINT_COMPARISON.csv、TARGET_QPS.csv、AUDIT.json。
- P1A_RECALL_QPS.png：四方法严格 Pareto 实测点，不平滑、不插值；PARETO_POINTS.csv 保留绘图来源。
