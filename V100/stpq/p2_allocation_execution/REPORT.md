# STPQ P2：自动分配、查询预算和球面分区系统验证

## 核心结论

1. 严格 A4-Hybrid 默认seed100正式质量通过 **2/5**，三主集 **2/3**；质量且达到有限oracle 95%吞吐的有 **0/5**。不得把拒选从分母删除。
2. 五集×三个seed质量通过 **7/15**，LODO默认seed质量通过 **2/5**。原始双模板的DEEP无候选与低维fallback严格分列。
3. GIST预算优化的最快固定目标达标点相对同轮A1主点为 **1.079×**，95%CI **[1.075, 1.081]**。固定绝对目标与同预算FP16损失是两种不同判断，不混用。预算/分区实验的共享GPU FP16扫描器主点为LAION 0.96014、Cohere 0.96716、GIST 0.91390；A4/oracle复用P1冻结参考评分器，对应0.96014/0.96717/0.91400。OpenAI两者为0.97703/0.97701。这些末位差异按各实验原始参考分别计入损失，不替换原始数值；固定绝对目标仍为0.95814/0.96517/0.91200。
4. 自研球面分区使用b3、K2000/20轮/seed100/frac1/B8192；每份分区重新拟合残差PCA并编码。LAION空簇导致已有native构造接口不支持时，缺失同分区误差参考会单列，不用跨分区误差替代。
5. A4只在达到全部预注册门槛时才可宣称可靠选型；否则保留为实证负结果和候选生成工具。降低校准开销本身不能补偿质量或性能失败。

## 协议与边界

起始提交 `3ae6c44e0b5620e2732d811854db3c7621b102ba`。TCR、V100、TF32及FP16降精度归约关闭。完整查询、精确GT、固定未中心化残差二阶矩PCA；原始FP32底库不参与正式检索排序。独占GPU，正反序5轮，每时段2预热+3次同步调用，报告10组均值中位数/IQR，速度配对bootstrap2000次。正式CUDA Recall与离线近邻IP RMSE分别标注。所有PCA/分区/索引大缓存留在本目录`.cache/`，不提交。

A4主候选为Top1切分+宽度分位点，主模板仅[16,8,4]/[10,8,7]。筛选256条与验证2048条ID互斥；100K抽样竞争集合补入精确Top100，因此抽样Coverage可能乐观。默认512，最多2048；最多完整编码3个。主统计门槛为查询配对bootstrap单侧上界、Bonferroni α=.05/6、50000次。点估计与未修正95%为独立对照。Percentile bootstrap并非有限样本分布无关保证，少量零差异样本可能给出过窄区间。

部署batch成本用base验证向量重复至10K（GIST1K）测量，重复样本只用于时延排序，不增加质量样本数。质量核查在候选选择前排除self；普通生产路径计时不推断其self质量。正式oracle在SELECTION_LOCK及LODO_LOCK之后由独立worker读取测试数据。

## P2-1：严格主方案

| Dataset | Selected | Recall CUDA | RMSE/native offline | Quality | QPS/oracle | Performance |
| --- | --- | --- | --- | --- | --- | --- |
| LAION | REJECT | N/A | N/A | False | N/A | False |
| COHERE | 224b10_32b8_512b7 | 0.96823 | 0.440 | True | 0.532 | False |
| GIST | 192b10_32b8_736b7 | 0.91270 | 0.486 | True | 0.570 | False |
| OPENAI | REJECT | N/A | N/A | False | N/A | False |
| DEEP | REJECT | N/A | N/A | False | N/A | False |

有限oracle为P1锁定候选与本轮候选及事前声明历史形状的并集；不是全空间全局最优。历史shape使用已存在的生产特化内核，其他配置用实验性通用内核。所有竞争配置在各集同张独占卡测量，CPU索引换入发生在预热前。

| Dataset | Top1 pool | Top3 audit pool | Oracle | Passing coverage Top1/Top3 | Fastest current/P1 in pool |
| --- | --- | --- | --- | --- | --- |
| LAION | 4 | 12 | 16 | 0.500 / 0.500 | True / True |
| COHERE | 8 | 24 | 32 | 0.250 / 0.625 | True / True |
| GIST | 8 | 22 | 40 | 0.133 / 0.467 | False / False |
| OPENAI | 8 | 24 | 29 | 0.333 / 1.000 | True / True |
| DEEP | 0 | 0 | 1 | N/A / N/A |  /  |

Top3是候选覆盖审计，不把历史快点插回主候选池。抽样代理对全库Coverage/Recall损失的Pearson、Spearman及小样本范围见 `p2_1/PROXY_CORRELATIONS.csv`；只在完整编码的最多3个候选上有直接全库校准对照，不能称为整个候选空间的无偏相关性。

| Rule | Quality /15 | False release /15 | False rejection /15 | Rejection /15 |
| --- | --- | --- | --- | --- |
| point | 9 | 2 | 1 | 4 |
| unadjusted | 9 | 0 | 3 | 6 |
| bonferroni | 7 | 0 | 5 | 8 |

三seed、A4-Sample、LODO明细见对应CSV。STATISTICAL_CONTROLS.csv 同时给出以全部15次为分母、以及以放行/拒选次数为分母的条件错误率。统计口径消融成本采用共享诊断执行按停止样本规模归因，未冒充独立worker计时；默认严格主方案另有独立成本重测。LODO在其他集base数据上依次比较后续大样本误放行、拒选、有效候选覆盖和实测校准成本；修复过一次成本单位实现错误，原锁保存在attempts，修正版仍早于所有正式oracle读取。

### 失败机制

LAION：严格主方案在seed100/42拒选，seed2026选择当前B3且正式质量通过；本轮没有把历史LAION误放行归因直接沿用为新事实。Cohere：最快达标A1仍在8点候选池内，但未进入抽样排序后的完整编码Top3；默认入选Mode B只有oracle吞吐的53.2%。GIST：最快达标的160/448/352切分未被Top1候选池保留，默认选择的192/32/736只有oracle吞吐的57.0%；Top3候选覆盖审计有所改善，但不能据此宣称新选择算法已获验证。OpenAI：点估计三seed均可选择正式质量达标点，未修正上界只有一个seed放行，严格修正全部拒选，说明统计保守性和样本波动必须单独讨论。DEEP：原始双模板没有合法候选，属于候选空间失败，不是置信区间拒选。

### 校准成本

| Dataset | Method | Wall seconds | Reduction vs A3 | Full builds | Torch peak MiB |
| --- | --- | --- | --- | --- | --- |
| LAION | A3_original_pool | 189.93 | N/A |  | 5479.6 |
| LAION | A3_matched_A4_pool | 46.17 | N/A |  | 5499.6 |
| LAION | A4_Hybrid | 35.12 | 0.815 | 3 | 9771.5 |
| LAION | A4_Sample | 16.25 | 0.914 | 1 | 6981.8 |
| COHERE | A3_original_pool | 470.34 | N/A |  | 8255.4 |
| COHERE | A3_matched_A4_pool | 103.47 | N/A |  | 8285.4 |
| COHERE | A4_Hybrid | 43.67 | 0.907 | 3 | 14057.7 |
| COHERE | A4_Sample | 22.99 | 0.951 | 1 | 10237.3 |
| GIST | A3_original_pool | 565.58 | N/A |  | 10297.7 |
| GIST | A3_matched_A4_pool | 105.77 | N/A |  | 10301.5 |
| GIST | A4_Hybrid | 41.78 | 0.926 | 3 | 16925.7 |
| GIST | A4_Sample | 24.38 | 0.957 | 1 | 12519.9 |
| OPENAI | A3_original_pool | 616.26 | N/A |  | 16431.6 |
| OPENAI | A3_matched_A4_pool | 170.30 | N/A |  | 16490.9 |
| OPENAI | A4_Hybrid | 74.40 | 0.879 | 3 | 26598.4 |
| OPENAI | A4_Sample | 36.27 | 0.941 | 1 | 19918.3 |
| DEEP | A3_original_pool | 0.28 | N/A |  | N/A |
| DEEP | A3_matched_A4_pool | 0.16 | N/A |  | N/A |
| DEEP | A4_Hybrid | 0.27 | 0.029 | 0 | N/A |
| DEEP | A4_Sample | 0.16 | 0.414 | 0 | N/A |

上表来自独立默认seed重测：GPU FP32 base和缓存PCA已就绪，计入native参考、伪GT、筛选、编码、验证、置信区间和测速。A4到512通过即停止，扩至2048的成本计入。A3两种候选池位于同一进程，其Torch峰值为进程累计高水位，不能把第二种池的数值当作单独重置后的峰值；NVML worker峰值也具有进程范围。首次三seed诊断共享中间数据的耗时没有冒充独立A4-Sample成本。敏感性和正式oracle另列；fresh PCA+单个事前候选构建时间见各集 `cost_remeasure/FRESH_BUILD.json`，不是所有候选fresh编码的总成本。

P2 的 A3 与 A4 重测使用相同的当前执行补偿方式；P1 历史 A3 的选型不能直接混作本轮 A3。历史结果来源和哈希见 HISTORICAL_SOURCES.csv；逐配置失败归因见 FAILURE_DIAGNOSIS.csv。独立测得 fresh PCA 阶段与缓存 PCA 校准耗时的相加值见 FRESH_COST_STAGE_SUM.csv，明确为分阶段求和，不是从零端到端直接计时。

## P2-2：预算优化

| Dataset | Config | top_c/R | Recall | QPS | Same-budget FP16 loss pp | Fixed-budget quality |
| --- | --- | --- | --- | --- | --- | --- |
| LAION | B3 | 32/256 | 0.95834 | 426799 | 0.180 | True |
| LAION | N1 | 48/128 | 0.96446 | 346475 | 0.934 | False |
| LAION | N2 | 48/128 | 0.96467 | 343313 | 0.913 | False |
| LAION | N3 | 48/128 | 0.97016 | 319416 | 0.364 | False |
| COHERE | A1 | 96/128 | 0.96651 | 337318 | 0.065 | True |
| COHERE | A2 | 128/128 | 0.97079 | 299334 | 0.538 | False |
| COHERE | B1 | 96/32 | 0.96733 | 205262 | -0.017 | True |
| GIST | A1 | 64/64 | 0.91230 | 331016 | 0.160 | True |
| GIST | A2 | 96/32 | 0.92790 | 357450 | 2.360 | False |

该表按固定绝对目标和存储/RMSE过滤，不要求同预算FP16损失也通过；后者独立显示。旧P1前沿保存在HISTORICAL_FRONTIERS.csv，标记historical_P1，未重跑整个旧网格。新曲线仅连接真实严格Pareto观测点。

| GIST target | Config | Status | top_c/R | Recall | QPS |
| --- | --- | --- | --- | --- | --- |
| 0.912 | A1 | PASS | 64/64 | 0.91230 | 331016 |
| 0.912 | A2 | PASS | 96/32 | 0.92790 | 357450 |
| 0.94 | A1 | PASS | 96/32 | 0.94240 | 307726 |
| 0.94 | A2 | PASS | 96/64 | 0.94650 | 333513 |
| 0.95 | A1 | PASS | 128/32 | 0.96080 | 267930 |
| 0.95 | A2 | PASS | 128/64 | 0.96520 | 294398 |

各新预算点相对同预算 Full FP16 的逐 query 配对置信区间见根目录 PAIRED_QUALITY_CI.csv；目标选择属于曲线探索，不作为 A4 独立泛化证据。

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

## P2-4：低维与外部验证

| DEEP config | Recall at64/128 | RMSE/native | Loss pp | Quality |
| --- | --- | --- | --- | --- |
| 32b8_64b8 | 0.81918 | 1.160 | 16.440 | False |
| 64b8_32b8 | 0.97301 | 1.197 | 1.057 | False |
| 32b9_64b7 | 0.81884 | 1.328 | 16.474 | False |
| 96b8 | 0.97900 | 1.178 | 0.458 | False |

补充group32 fallback：

| Method | top_c/R | Recall | RMSE/native | QPS | Resident MiB | Query extra MiB | Quality |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Uniform8 group32 | 64/128 | 0.97933 | 1.147 | 126293 | 119.04 | 837.93 | False |
| Uniform8 single | 64/128 | 0.97900 | 1.178 | 114723 | 111.41 | 651.01 | False |

DEEP所有码长均除以原始96D，native实际128D padding只计入其真实常驻字节，不把它当作本方法可超8-bit的理由。group32临时解码在GPU查询计时内，紧凑索引常驻量与临时FP16工作区/查询峰值分别报告。OpenAI曲线位于p2_4/OPENAI。外部数据盘点未确认一个规则设计从未接触且具备独立base/query/GT的新增集合，因此独立外部验证仍待完成，没有重拆已有查询。

## 验收与下一步

| Experiment | Execution | Quality target | Performance target | Cost target |
| --- | --- | --- | --- | --- |
| P2-1 | PASS | FAIL | FAIL | PASS |
| P2-2 | PASS | Fixed absolute target and same-budget FP16 loss reported separately | PASS | NOT_APPLICABLE |
| P2-3 | PASS with unsupported LAION same-partition native reference | 1/3; FAIL | Measured common-target comparisons; no universal speed requirement | NOT_APPLICABLE |
| P2-4 | PASS for available datasets; external validation pending | FAIL | No quality-passing DEEP fallback | NOT_APPLICABLE |

| Item | Target | Observed | Status |
| --- | --- | --- | --- |
| A4 primary quality | 3/3 | 2/3 | FAIL |
| A4 five-dataset quality | ≥4/5 | 2/5 | FAIL |
| A4 ≥95% finite-oracle QPS | ≥4/5 | 0/5 | FAIL |
| A4 seed robustness | ≥14/15 | 7/15 | FAIL |
| LODO quality | ≥4/5 | 2/5 | FAIL |
| GIST budget speed | ≥1.05 and CI lower>1 | 1.079 | PASS |

建议严格质量部署继续保留LAION B3（128/128/256，32/256/32）、Cohere A1（192/192/384，96/128/32）、GIST A1（160/448/352，64/64/16）。GIST A2（128/576/256，96/32/16）只作为固定绝对召回目标下的速度备选，不标为四项质量均通过。Cohere球面分区+A1可作为完整系统候选。A4若未达到预注册泛化目标，论文可报告筛选/校准成本与失败机制，但不能宣称可靠通用自动分配。GIST预算优化仅能按对应目标口径主张收益；球面分区收益、量化损失和执行时延分别解释。未来改进假设必须重新锁定并独立验证。

## 图表

- `figures/A4_SELECTION_AND_ERRORS.png`；矢量副本 `.pdf`。
- `figures/CALIBRATION_COST.png`；矢量副本 `.pdf`。
- `figures/BUDGET_PARETO.png`；矢量副本 `.pdf`。
- `figures/PARTITION_SYSTEM_COMPARISON.png`；矢量副本 `.pdf`。
- `figures/LOW_DIMENSION_AND_OPENAI.png`；矢量副本 `.pdf`。
- `figures/DEEP_FALLBACK.png`；矢量副本 `.pdf`。

原始计时、逐query统计和来源hash均保留。源码README提供可复现命令；失败记录在attempts和logs。未修改历史实验、生产kernel或论文文件。
