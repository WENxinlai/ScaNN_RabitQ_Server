# DEEP P3补充实测

复用P2冻结非原生cuVS来源分区、PCA与完整查询；本轮重新编码和同卡实测，不拼接历史QPS。所有失败配置保留。

| config_id | average_bits | stage1_dim | resident_mib | resident_ratio | recall | coverage | loss_pp | neighbor_ratio | qps | old_quality_pass | relaxed_payload_quality_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A9333 | 9.33333 | 32 | 130.483 | 0.849009 | 0.81525 | 0.82026 | 16.833 | 4.62885 | 143007 | False | False |
| B8333 | 8.33333 | 64 | 122.853 | 0.799367 | 0.97457 | 0.97825 | 0.901 | 0.804739 | 129104 | False | False |

DEEP的位宽以原始96D为分母；native按实际128D padding计完整存储。放宽码长不改变旧≤8-bit门槛。OpenAI A7333/B7333具有相同码字预算和256D粗排，但FP16与紧凑段scale数不同，完整MiB按实测比较。计时沿用P2：每个3调用组的前后同步，组wall-clock除以3；原始记录为10组均值。同预算精度与速度表见EQUAL_PAYLOAD_WIDTH_COMPARISON.csv（若适用）。曲线择优属于探索性，未执行LAION式独立胜出点复测。

各预算的FP16相对损失、Coverage及查询额外显存以PER_POINT_QUALITY.csv为准。CURVE_RESULTS中的离线RMSE为表示级常量，继承的offline/coverage/quality字段属于固定主点元数据；不得将其当成每个预算的质量。

TARGET_QPS仅按绝对Recall选择，额外同时通过质量门槛的结果见QUALITY_ELIGIBLE_TARGETS.csv，不能混用。

| config_id | target | recall | qps | top_c | R | status |
| --- | --- | --- | --- | --- | --- | --- |
| A9333 | 0.9 | N/A | N/A | N/A | N/A | INFEASIBLE |
| B8333 | 0.9 | 0.9408 | 234964 | 32 | 64 | PASS |
| cuVS individual | 0.9 | 0.95555 | 299347 | 32 | 0 | PASS |
| Full FP16 | 0.9 | 0.95855 | 1.55904e+06 | 32 | 0 | PASS |
| A9333 | 0.95 | N/A | N/A | N/A | N/A | INFEASIBLE |
| B8333 | 0.95 | 0.95097 | 226838 | 32 | 128 | PASS |
| cuVS individual | 0.95 | 0.95555 | 299347 | 32 | 0 | PASS |
| Full FP16 | 0.95 | 0.95855 | 1.55904e+06 | 32 | 0 | PASS |
| A9333 | 0.98 | N/A | N/A | N/A | N/A | INFEASIBLE |
| B8333 | 0.98 | 0.98104 | 91293.5 | 96 | 128 | PASS |
| cuVS individual | 0.98 | 0.98666 | 152800 | 96 | 0 | PASS |
| Full FP16 | 0.98 | 0.98358 | 970936 | 64 | 0 | PASS |
