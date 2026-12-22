# LAION_S101 P4结果

| dataset | curve_points | expected_points | preferred_lowest_memory_fixed_A | preferred_mib | preferred_ratio | has_fixed_A | native_mib | confirmed_fixed_A | confirmed_fixed_A_mib | confirmed_fixed_A_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAION_S101 | 126 | 126 | A950 | 601.886 | 1.16013 | True | 518.811 | A950 | 601.886 | 1.16013 |

## 独立复测：实际显存≤100%/120%/150%

| cap | target | config_id | resident_mib | recall | qps | speedup | speedup_low | speed_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.95 | A800 | 511.208 | 0.95218 | 177491 | 1.04773 | 1.04713 | PASS |
| 1 | 0.95814 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_APPLICABLE |
| 1 | 0.97 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_APPLICABLE |
| 1.2 | 0.95 | A950 | 601.886 | 0.95765 | 517960 | 3.05753 | 3.05462 | PASS |
| 1.2 | 0.95814 | A950 | 601.886 | 0.96304 | 438083 | 3.30116 | 3.25849 | PASS |
| 1.2 | 0.97 | A950 | 601.886 | 0.97163 | 292942 | 2.61364 | 2.59643 | PASS |
| 1.5 | 0.95 | A1100 | 692.565 | 0.95674 | 604415 | 3.56787 | 3.54332 | PASS |
| 1.5 | 0.95814 | A1100 | 692.565 | 0.96845 | 479437 | 3.61279 | 3.56766 | PASS |
| 1.5 | 0.97 | A1100 | 692.565 | 0.97428 | 401315 | 3.58055 | 3.5555 | PASS |

## 固定对照

| a | b | target | a_recall | b_recall | a_over_b_speedup | speedup_low | targets_met |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A950_tc48_r128 | cuVS_individual_tc32_r0 | 0.95 | 0.95765 | 0.957844 | 3.05753 | 3.05462 | True |
| A950_tc64_r128 | cuVS_individual_tc32_r0 | 0.95814 | 0.96304 | 0.957844 | N/A | N/A | False |
| A950_tc96_r256 | cuVS_individual_tc48_r0 | 0.97 | 0.97163 | 0.969553 | N/A | N/A | False |

## 旧四门槛诊断（不作为本轮放宽显存的否决条件）

| config_id | recall | loss_pp | neighbor_ratio | resident_mib | old_four_gates |
| --- | --- | --- | --- | --- | --- |
| A800 | 0.92882 | 3.786 | 2.61091 | 511.208 | False |
| A950 | 0.94895 | 1.773 | 1.99753 | 601.886 | False |
| A1100 | 0.95778 | 0.89 | 0.885869 | 692.565 | False |
| B3 | 0.96097 | 0.571 | 0.303372 | 514.987 | False |

## 固定A索引：全部主目标独立速度通过

| config_id | resident_mib | resident_ratio | speedup_min | speedup_max |
| --- | --- | --- | --- | --- |
| A950 | 601.886 | 1.16013 | 2.61364 | 3.30116 |
| A1100 | 692.565 | 1.33491 | 3.56787 | 3.61279 |

## B模板额外价值（同显存上限、同目标）

| cap | target | A_point | B_point | B_over_A | low | status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.75 | 0.95 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.75 | 0.95814 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.75 | 0.97 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.9 | 0.95 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.9 | 0.95814 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.9 | 0.97 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 1 | 0.95 | A800_tc256_r256 | B3_tc32_r128 | 2.88938 | 2.88217 | B_CLEAR_GAIN |
| 1 | 0.95814 | N/A | B3_tc32_r128 | N/A | N/A | B_BRIDGES_TARGET |
| 1 | 0.97 | N/A | B3_tc48_r128 | N/A | N/A | B_BRIDGES_TARGET |
| 1.2 | 0.95 | A950_tc48_r128 | B3_tc32_r128 | 0.990112 | 0.987196 | NO_CONFIRMED_B_GAIN |
| 1.2 | 0.95814 | A950_tc64_r128 | B3_tc32_r128 | 1.17064 | 1.16913 | B_CLEAR_GAIN |
| 1.2 | 0.97 | A950_tc96_r256 | B3_tc48_r128 | 1.36179 | 1.3607 | B_CLEAR_GAIN |
| 1.5 | 0.95 | A1100_tc32_r128 | B3_tc32_r128 | 0.848487 | 0.845328 | NO_CONFIRMED_B_GAIN |
| 1.5 | 0.95814 | A1100_tc48_r128 | B3_tc32_r128 | 1.06967 | 1.06635 | B_CLEAR_GAIN |
| 1.5 | 0.97 | A1100_tc64_r128 | B3_tc48_r128 | 0.994043 | 0.993963 | NO_CONFIRMED_B_GAIN |

每条曲线固定编码，R择优明确标注；跨索引上限表与固定索引表分开。显存主列沿用P3查询所需index+ID映射口径，native保留的构建workspace另外列出，不隐藏进程分配。CUDA实际评分与完整FP32重构离线RMSE分列。全分区探测仍受local_k/Top-R约束。
