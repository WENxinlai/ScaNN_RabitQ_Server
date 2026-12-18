# p2_2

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
