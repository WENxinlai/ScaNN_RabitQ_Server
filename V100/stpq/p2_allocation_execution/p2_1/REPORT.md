# p2_1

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
