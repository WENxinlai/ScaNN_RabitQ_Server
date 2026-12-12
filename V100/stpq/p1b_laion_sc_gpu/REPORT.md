# P1-B：LAION 存储–计算解耦 STPQ CUDA v3

固定原生 cuVS K=2000 分区，990,448×512D 底库、10K 独立查询。128D 10-bit + 128D 8-bit + 256D 7-bit；逐段 FP32 scale，两份 FP16 β。仅新增 decoupled_sc_v3 和本结果目录。

本轮结论：等常驻存储与全量精度对齐通过。主点 QPS 为 427144.81，相对历史 cuVS individual 为 2.620×，相对旧 v2 / Full FP16 为 0.645× / 0.790×。在线低位解码方案可运行并保留对 cuVS 的优势，但未达到旧 v2 或 Full FP16 的速度。


## 常驻显存与全量精度

- 按实际 GPU storage 指针去重：540,002,500 B = **514.986515 MiB**；cuVS 8-bit 为 518.810547 MiB。完整清单见 LAION/INDEX_AUDIT.json。
- 主点 top_c=32 / R=256 / local_k=32：CUDA Recall **0.95834**，离线 0.95833，偏差 **0.001 pp**；Stage 1 GT 覆盖率 0.95983。
- 最终模式：FP16 beta_delta。相对 P0.6b 同分区 Full FP16 0.96014 的损失为 0.180 pp。
- GPU 索引始终存真实紧凑码字，无常驻展开 FP16 head。查询、路由与临时候选不属于索引存储；2 个 FP16 β合计4B/vec。
- 相比旧 v2 756.795 MiB，常驻减少 31.95%。

## 主点与 R=128 权衡

| 方法 | R | Recall@10 | QPS | 主点 v3 / 该方法 |
|---|---:|---:|---:|---:|
| Ours v3 (Equal-storage STPQ) | 256 | 0.958340 | 427144.81 | 1.000× |
| cuVS IVF-RaBitQ (individual) |  | 0.959980 | 163040.26 | 2.620× |
| STPQ v2 (Frozen) | 128 | 0.955640 | 662474.82 | 0.645× |
| Cluster-Centric Full FP16 |  | 0.960140 | 540497.44 | 0.790× |
| Ours v3 (Equal-storage STPQ) | 128 | 0.957130 | 512682.98 | 0.833× |

R=128 的 QPS 相对 R=256 提高 20.03%，但相对 Full FP16 的召回损失为 0.301 pp，超过0.20pp参考线；因此继续推荐R=256作为精度合格主点。

所有主点 top_c=32。新主点 R=256，旧 v2 冻结 R=128；不是相同精排候选预算的架构单因素对照。R=128 新点仅用于权衡表，不混入 R=256 主曲线。

## Recall ≥ 0.95 的最快实测点

| 方法 | top_c | Recall | QPS | v3 / 该方法 |
|---|---:|---:|---:|---:|
| Ours v3 (Equal-storage STPQ) | 32 | 0.958340 | 427144.81 | 1.000× |
| STPQ v2 (Frozen) | 32 | 0.955640 | 662474.82 | 0.645× |
| Cluster-Centric Full FP16 | 32 | 0.960140 | 540497.44 | 0.790× |
| cuVS IVF-RaBitQ (individual) | 32 | 0.959980 | 163040.26 | 2.620× |

各方法实际 Recall 不同，取正反序均达标的最快实测点，不插值。三条基线仅复用历史 RAW.csv 的6组时间并重新取中位数，未同期重跑，跨时间波动未消除。

## 分阶段时间与解包诊断

| 阶段 | β on 中位数 ms | 占比 % |
|---|---:|---:|
| preprocess | 0.449536 | 1.92 |
| coarse | 2.856960 | 12.20 |
| routing | 0.089088 | 0.38 |
| stage1 | 12.149760 | 51.89 |
| merge_rerank | 7.868416 | 33.61 |

Stage1 β on/off 为 12.149760/11.768832 ms，差 0.380928 ms。包含候选选择路径变化和计时波动，不是纯加法/读取指令耗时；β-off 精排输出不作质量结论。

| 独立 Stage1 诊断 | 中位数 ms |
|---|---:|
| expanded_fp16_beta_on | 9.305600 |
| packed_beta_off | 11.874304 |
| packed_beta_on | 12.713984 |

同一查询/路由/候选下，压缩读取并在线解码相对预展开 FP16 的 Stage1 时间比为 1.366×，差 3.408384 ms。两者 Stage1 分数与候选逐位一致。该差同时含读取字节量、缓存及解包开销，不能当作单独位移指令成本。
展开 head 只在正式 QPS 全部结束后的独立诊断中临时分配，额外字节见 UNPACK_AUDIT.json；它不符合本轮等存储部署约束。CUDA event 阶段中位数之和不同于同步 wall-clock，不能据此前后混算 QPS。

## 数值审计

| 模式 | Recall | 相对离线 pp | 分数公式最大误差 |
|---|---:|---:|---:|
| FP16 beta_delta | 0.95834 | 0.001 | 1.192093e-07 |
| direct FP16 beta_total cancellation | 0.95835 | 0.002 | 1.192093e-07 |
| direct cancellation + FP32 query/head-decode correction | 0.95833 | 0.000 | 1.192093e-07 |

首先测试 FP16 β_delta；仅当偏差超过0.02pp时启用等存储修正：直接减 β_head 加 β_total，并加入 Σ[(q32−q16)·h16 + q32·(h32−h16)]。h32 为低位码×FP32 scale，h16 为片上还原值；同时补偿查询和候选头部的 FP16 舍入。本轮 delta 已通过，正式 QPS 未启用此额外补偿；修正模式仅保留精度对照。
β_delta 与直接抵消的最大偏置误差 3.033876e-05；两模式 Top10集合改变的查询数 3。

## 运行协议与适用范围

- top_c=4/8/16/24/32/48/64/96/128/256/512/1024/2000，R=256、local_k=32；tc=4最多产生128个局部候选，不足R的位置以无效ID填充。另测 tc32/R128/local32。
- FP32 GPU query→GPU原始Top10 IDs，含旋转、L2选簇、路由、WMMA、融合精排和ID处理，排除建库/JIT/初始传输。正反序各2warm+3组×3同步wall-clock；QPS=10000/六组每调用均值的中位数。
- 10-bit 每16维5个uint32、8-bit每16维4个uint32在片上还原；32条查询共享候选块；7-bit每32维7个uint32，Stage2使用FP32查询。共享堆支持2000簇与256候选。
- base/query/GT/centers/labels/P′/码字/scale/β哈希沿用P0.6b；TF32及FP16降精度归约关闭。小规模CUDA oracle覆盖位流布局、部分tile、R256后128个调试条目和无效候选。
- 固定分区不保证cuVS原生旋转L2与未旋转FP32 L2在边界上逐位选相同簇；沿用既有ROUTING_AUDIT，不重新分区。
- 本轮满足显存与数值条件是否转化为速度优势，以以上实测表为准；未启动其他数据集或下一轮调优。

## 文件与图

- BENCH_RESULTS.csv（52个主曲线点+1个R128点）、MAIN_POINT_COMPARISON.csv、TARGET_QPS.csv、STAGE_BREAKDOWN.csv、UNPACK_DIAGNOSTIC.csv、AUDIT.json。
- P1B_LAION_RECALL_QPS.png：四方法严格Pareto实测点，展示等显存版相对历史cuVS、旧v2与K-tiled Full FP16的位置；不平滑不插值。
