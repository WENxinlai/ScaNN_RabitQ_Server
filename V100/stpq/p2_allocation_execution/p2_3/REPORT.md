# p2_3

## P2-3：固定配置与球面分区

| Dataset | Partition | STPQ Recall | FP16 Recall | Loss pp | RMSE/native | Resident MiB | Four gates | Absolute target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAION | cuvs | 0.95834 | 0.96014 | 0.180 | 0.789 | 514.99 | True | True |
| LAION | spherical | 0.96719 | 0.97010 | 0.291 | N/A | 514.99 | False | True |
| COHERE | cuvs | 0.96651 | 0.96716 | 0.065 | 0.521 | 763.43 | True | True |
| COHERE | spherical | 0.97637 | 0.97723 | 0.086 | 0.515 | 763.43 | True | True |
| GIST | cuvs | 0.91230 | 0.91390 | 0.160 | 0.421 | 934.00 | True | True |
| GIST | spherical | 0.93370 | 0.93610 | 0.240 | 0.396 | 934.00 | False | True |

| Dataset | Partition | Partition s | PCA s | Encode/layout s | Resident MiB | E1 |
| --- | --- | --- | --- | --- | --- | --- |
| LAION | cuvs | N/A | 0.064 | 6.035 | 514.99 | 0.7749 |
| LAION | spherical | 1.071 | 0.021 | 5.969 | 514.99 | 0.7945 |
| COHERE | cuvs | N/A | 0.151 | 6.339 | 763.43 | 0.7917 |
| COHERE | spherical | 74.031 | 0.041 | 6.278 | 763.43 | 0.8019 |
| GIST | cuvs | N/A | 0.126 | 8.246 | 934.00 | 0.7999 |
| GIST | spherical | 1.676 | 0.053 | 8.182 | 934.00 | 0.8072 |

缺失同分区native参考的行不能判四项质量PASS。原生cuVS系统查询是独立对照；同召回速度只从共同目标已达标的实际点计算。常驻显存按实际storage去重；峰值包含进程中的构建和诊断缓冲，不能与索引大小混为一谈。所有分区都有独立hash、PCA谱、E1、Route/Candidate Coverage与建库阶段记录。

| Dataset | System | Target | top_c | Recall | QPS | Speed/native |
| --- | --- | --- | --- | --- | --- | --- |
| LAION | cuvs_FP16 | 0.95814 | 32 | 0.96014 | 540335 | 3.251 |
| LAION | cuvs_STPQ | 0.95814 | 32 | 0.95834 | 426466 | 2.566 |
| LAION | native_cuvs_individual | 0.95814 | 32 | 0.95995 | 166219 | 1.000 |
| LAION | spherical_FP16 | 0.95814 | 24 | 0.96020 | 531769 | 3.199 |
| LAION | spherical_STPQ | 0.95814 | 32 | 0.96719 | 412532 | 2.482 |
| COHERE | cuvs_FP16 | 0.96517 | 96 | 0.96716 | 139991 | 2.603 |
| COHERE | cuvs_STPQ | 0.96517 | 96 | 0.96651 | 337359 | 6.274 |
| COHERE | native_cuvs_individual | 0.96517 | 96 | 0.96715 | 53771 | 1.000 |
| COHERE | spherical_FP16 | 0.96517 | 96 | 0.97723 | 98911 | 1.839 |
| COHERE | spherical_STPQ | 0.96517 | 96 | 0.97637 | 304972 | 5.672 |
| GIST | cuvs_FP16 | 0.912 | 64 | 0.91390 | 102578 | 3.400 |
| GIST | cuvs_STPQ | 0.912 | 64 | 0.91230 | 328027 | 10.872 |
| GIST | native_cuvs_individual | 0.912 | 96 | 0.94810 | 30172 | 1.000 |
| GIST | spherical_FP16 | 0.912 | 64 | 0.93610 | 86480 | 2.866 |
| GIST | spherical_STPQ | 0.912 | 64 | 0.93370 | 301876 | 10.005 |

以上各系统均取达到固定共同目标的最快实测点，实际召回不必逐位相等，未插值。速度置信区间、路由/粗筛/精排损失分解、建库各阶段和内存清单分别见 SYSTEM_TARGET_COMPARISON.csv、LOSS_DECOMPOSITION.csv、BUILD_MEMORY_COMPARISON.csv 和 STAGE_BREAKDOWN.csv。原生 cuVS 分区复用缓存，没有将其分区时间填成 0。worker 峰值包含同进程两份分区及质量参考，不能当作独立单索引构建峰值。

- LAION spherical A4: Same-partition native error reference unavailable for empty clusters; A4 RMSE acceptance cannot be evaluated。
- COHERE spherical A4 selected: `192b16_192b8_384b4`；[('frozen', 0.97637, True), ('A4_Hybrid', 0.97637, True)]。
- GIST spherical A4 selected: `None`；[('frozen', 0.9337, False)]。
