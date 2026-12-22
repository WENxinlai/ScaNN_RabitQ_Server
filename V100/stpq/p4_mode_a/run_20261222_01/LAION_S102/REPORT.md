# LAION_S102 P4结果

| dataset | curve_points | expected_points | preferred_lowest_memory_fixed_A | preferred_mib | preferred_ratio | has_fixed_A | native_mib | confirmed_fixed_A | confirmed_fixed_A_mib | confirmed_fixed_A_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAION_S102 | 126 | 126 | A950 | 601.886 | 1.16013 | True | 518.811 | A950 | 601.886 | 1.16013 |

## 独立复测：实际显存≤100%/120%/150%

| cap | target | config_id | resident_mib | recall | qps | speedup | speedup_low | speed_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.95 | A800 | 511.208 | 0.95087 | 178097 | 1.06119 | 1.05631 | PASS |
| 1 | 0.95814 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_APPLICABLE |
| 1 | 0.97 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_APPLICABLE |
| 1.2 | 0.95 | A950 | 601.886 | 0.95566 | 520294 | 3.10016 | 3.08721 | PASS |
| 1.2 | 0.95814 | A950 | 601.886 | 0.96118 | 438604 | 3.31704 | 3.30152 | PASS |
| 1.2 | 0.97 | A950 | 601.886 | 0.97075 | 293512 | 2.66189 | 2.66067 | PASS |
| 1.5 | 0.95 | A1100 | 692.565 | 0.95387 | 607317 | 3.61869 | 3.60321 | PASS |
| 1.5 | 0.95814 | A1100 | 692.565 | 0.96673 | 481411 | 3.64078 | 3.62401 | PASS |
| 1.5 | 0.97 | A1100 | 692.565 | 0.97294 | 401987 | 3.64566 | 3.64283 | PASS |

## 固定对照

| a | b | target | a_recall | b_recall | a_over_b_speedup | speedup_low | targets_met |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A950_tc48_r128 | cuVS_individual_tc32_r0 | 0.95 | 0.95566 | 0.955159 | 3.10016 | 3.08721 | True |
| A950_tc64_r128 | cuVS_individual_tc32_r0 | 0.95814 | 0.96118 | 0.955159 | N/A | N/A | False |
| A950_tc96_r256 | cuVS_individual_tc48_r0 | 0.97 | 0.97075 | 0.968449 | N/A | N/A | False |

## 旧四门槛诊断（不作为本轮放宽显存的否决条件）

| config_id | recall | loss_pp | neighbor_ratio | resident_mib | old_four_gates |
| --- | --- | --- | --- | --- | --- |
| A800 | 0.92572 | 3.808 | 2.61508 | 511.208 | False |
| A950 | 0.9463 | 1.75 | 2.0046 | 601.886 | False |
| A1100 | 0.95499 | 0.881 | 0.888477 | 692.565 | False |
| B3 | 0.95833 | 0.547 | 0.305031 | 514.987 | False |

## 固定A索引：全部主目标独立速度通过

| config_id | resident_mib | resident_ratio | speedup_min | speedup_max |
| --- | --- | --- | --- | --- |
| A950 | 601.886 | 1.16013 | 2.66189 | 3.31704 |
| A1100 | 692.565 | 1.33491 | 3.61869 | 3.64566 |

## B模板额外价值（同显存上限、同目标）

| cap | target | A_point | B_point | B_over_A | low | status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.75 | 0.95 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.75 | 0.95814 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.75 | 0.97 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.9 | 0.95 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.9 | 0.95814 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.9 | 0.97 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 1 | 0.95 | A800_tc256_r256 | B3_tc32_r128 | 2.88969 | 2.88633 | B_CLEAR_GAIN |
| 1 | 0.95814 | N/A | B3_tc32_r256 | N/A | N/A | B_BRIDGES_TARGET |
| 1 | 0.97 | N/A | B3_tc48_r128 | N/A | N/A | B_BRIDGES_TARGET |
| 1.2 | 0.95 | A950_tc48_r128 | B3_tc32_r128 | 0.989146 | 0.988604 | NO_CONFIRMED_B_GAIN |
| 1.2 | 0.95814 | A950_tc64_r128 | B3_tc32_r256 | 0.977227 | 0.976931 | NO_CONFIRMED_B_GAIN |
| 1.2 | 0.97 | A950_tc96_r256 | B3_tc48_r128 | 1.36296 | 1.36157 | B_CLEAR_GAIN |
| 1.5 | 0.95 | A1100_tc32_r128 | B3_tc32_r128 | 0.84741 | 0.846879 | NO_CONFIRMED_B_GAIN |
| 1.5 | 0.95814 | A1100_tc48_r128 | B3_tc32_r256 | 0.890332 | 0.890094 | NO_CONFIRMED_B_GAIN |
| 1.5 | 0.97 | A1100_tc64_r128 | B3_tc48_r128 | 0.995167 | 0.994445 | NO_CONFIRMED_B_GAIN |

每条曲线固定编码，R择优明确标注；跨索引上限表与固定索引表分开。显存主列沿用P3查询所需index+ID映射口径，native保留的构建workspace另外列出，不隐藏进程分配。CUDA实际评分与完整FP32重构离线RMSE分列。全分区探测仍受local_k/Top-R约束。
