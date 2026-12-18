# P0-1：同宽度 Uniform8 / Mixed Precision 对照

四个配置完整执行。B0/B1 均未通过召回与 RMSE 门槛，B2/B3 均通过。实验执行 PASS 与方案效果 FAIL 分开记录。

| Config | Bits | Dims | Resident MiB | Neighbor IP RMSE | RMSE / cuVS | Coverage@R | Recall@10 | Loss pp | Recall pass | RMSE pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | [8, 8] | [256, 256] | 511.208 | 0.000112765 | 1.07625 | 0.95986 | 0.95741 | 0.273 | FAIL | FAIL |
| B1 | [8, 8, 8] | [128, 128, 256] | 514.987 | 0.000114501 | 1.09282 | 0.95982 | 0.95738 | 0.276 | FAIL | FAIL |
| B2 | [9, 7] | [256, 256] | 511.208 | 8.56178e-05 | 0.81715 | 0.95986 | 0.95816 | 0.198 | PASS | PASS |
| B3 | [10, 8, 7] | [128, 128, 256] | 514.987 | 8.26495e-05 | 0.78882 | 0.95983 | 0.95834 | 0.18 | PASS | PASS |

## 控制变量与存储

所有方案平均码字 8 bit/dim、Stage 1 256D、R=256、local_k=32、top_c=32，完整 LAION 10K 查询。B0/B2 使用相同 256/256 边界及旋转；B1/B3 使用相同 128/128/256 边界及旋转，变换 SHA256 逐字相同。B0/B2 与 B1/B3 的跨组比较同时改变段数/旋转，不能全部归因于位宽。

| Config | Payload bit/dim | Stage1 code B/vec | Stage2 code B/vec | Scale B/vec | Resident bytes | Memory / cuVS | Theory distortion | Theory / Uniform8 | Residual NMSE | Stage1 neighbor RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 8 | 256 | 256 | 8 | 536040708 | 0.985347 | 1.63701e-05 | 1 | 4.79814e-05 | 0.020688 |
| B1 | 8 | 256 | 256 | 12 | 540002500 | 0.992629 | 1.63701e-05 | 1 | 4.31282e-05 | 0.0206874 |
| B2 | 8 | 288 | 224 | 8 | 536040708 | 0.985347 | 1.77593e-05 | 1.08487 | 5.27076e-05 | 0.0206853 |
| B3 | 8 | 288 | 224 | 12 | 540002500 | 0.992629 | 1.88728e-05 | 1.15289 | 5.44426e-05 | 0.0206853 |

Resident 完整计入码字、每非 FP16 段 4B scale、两份 FP16 β 共4B、IDs、offsets、centers、cluster sizes、P′、非零与零向量映射。离线展开的 FP32/FP16 残差、原底库及查询属于验证工作区，不属于部署索引。

## 配对差值与归因

| Config | Recall delta vs B3 pp | 95% CI low pp | 95% CI high pp | Relative FP16 Stage1 loss pp | Stage2 loss pp |
| --- | --- | --- | --- | --- | --- |
| B0 | -0.093 | -0.130025 | -0.06 | 0.028 | 0.245 |
| B1 | -0.096 | -0.129 | -0.066975 | 0.032 | 0.244 |
| B2 | -0.018 | -0.043 | 0.007 | 0.028 | 0.17 |
| B3 | 0 | 0 | 0 | 0.031 | 0.149 |

按 query 配对重采样 2000 次，seed=100。B3 相对 B1 提升 **0.096 pp**，95% CI **[0.066975, 0.129] pp**；相对 B2 提升 **0.018 pp**，95% CI **[-0.007, 0.043] pp**，后者不支持显著优势。四组 Stage1 coverage 仅相差0.004 pp，主要精度差别发生在完整表示精排。B2 仅高于质量线0.002 pp，后续 CUDA 归约/舍入可能改变是否达标，不能提前承诺部署通过。

**代理目标存在明确错位**：B3理论失真为Uniform8的1.1529倍，实测残差NMSE为5.4443e-5，甚至高于B1的4.3128e-5；但B3近邻IP RMSE更低、Recall更高。全残差重构MSE与带中心偏置补偿的近邻内积误差并非同一目标，不能用前者的最优性直接保证后者。当前四组没有单独关闭β，因此只能确认目标排序不一致，不能把全部差异单独归因于β。

## 固定 tau=0.90 的语义去重诊断

真值使用精确 GT Top1 的 FP64 内积；预测使用实际近似返回结果的最高近似分数，不做精确 witness 修复。该口径与历史 host-to-host 去重性能实验有区别，不报 QPS。近阈值固定窗口 |GT max IP−0.90|≤0.01。

| Config | Subset | N | TP | FP | FN | TN | Precision | Recall | Flips | Witness score RMSE | Global-max score RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | all | 10000 | 2238 | 1 | 0 | 7761 | 0.999553 | 1 | 1 | 0.000100623 | 0.00353347 |
| B0 | near_threshold_0.01 | 955 | 455 | 1 | 0 | 499 | 0.997807 | 1 | 1 | 6.3194e-05 | 6.3194e-05 |
| B1 | all | 10000 | 2238 | 0 | 0 | 7762 | 1 | 1 | 0 | 0.000103852 | 0.00353376 |
| B1 | near_threshold_0.01 | 955 | 455 | 0 | 0 | 500 | 1 | 1 | 0 | 6.82656e-05 | 6.85096e-05 |
| B2 | all | 10000 | 2238 | 1 | 0 | 7761 | 0.999553 | 1 | 1 | 7.87719e-05 | 0.00353056 |
| B2 | near_threshold_0.01 | 955 | 455 | 1 | 0 | 499 | 0.997807 | 1 | 1 | 5.09298e-05 | 5.09298e-05 |
| B3 | all | 10000 | 2238 | 0 | 0 | 7762 | 1 | 1 | 0 | 7.66891e-05 | 0.00353002 |
| B3 | near_threshold_0.01 | 955 | 455 | 0 | 0 | 500 | 1 | 1 | 0 | 4.75709e-05 | 4.75709e-05 |

四个配置均找回2238条真重复查询；B0/B2各1个假阳性，B1/B3为0。这个阈值诊断没有证明 Uniform8 可替代高精度 Top10 检索；其 Recall@10 和近邻 RMSE 仍不达标。Global-max 误差还包含检索遗漏，不能当作纯量化误差。

## 归档参考（不参与新的同宽度四组对照）

Full FP16 Recall=0.96014；cuVS individual 近邻 RMSE=1.0477612467251752e-4，原生主点 Recall=0.9599816667。历史 Uniform8 单段512D Stage1：Recall=0.96166，RMSE=0.00010534731。512D参考的粗排信息量不同，不能用其结果替代本轮256D公平比较。

| Archived source | SHA256 |
| --- | --- |
| /home/lwx/V100/stpq/sec3_and_modeb_study/offline/LAION/FP16_REFERENCE.json | 3a942c8d6ca67592f9eaebf8299ca0894c93aadcd3723217b52a2f6bf26c320f |
| /home/lwx/V100/stpq/sec3_and_modeb_study/offline/LAION/configs/D512B8_D0B0_D0B0_S1/RESULT.json | e665f2361e6f28611e272bec10617f2156c7dae6e9ae34fc3bd26958c008dfde |
| /home/lwx/V100/stpq/p2a_validation/INTERLEAVED_MAIN_BENCH.csv | e6ca16e5a6d4d361c866cf96c0b40e760fb529a09d1d5fa143a13153c68a5396 |
| /home/lwx/V100/stpq/pure_quant_comparison/SUMMARY.csv | 88a7dc66dc951f78e83904967dc67c3df937a8a91ae5e96cc7fc3d374b65f95b |
