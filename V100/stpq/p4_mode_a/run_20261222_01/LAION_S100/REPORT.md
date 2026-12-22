# LAION_S100 P4结果

| dataset | curve_points | expected_points | preferred_lowest_memory_fixed_A | preferred_mib | preferred_ratio | has_fixed_A | native_mib | confirmed_fixed_A | confirmed_fixed_A_mib | confirmed_fixed_A_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAION_S100 | 126 | 126 | A950 | 601.886 | 1.16013 | True | 518.811 | A950 | 601.886 | 1.16013 |

## 独立复测：实际显存≤100%/120%/150%

| cap | target | config_id | resident_mib | recall | qps | speedup | speedup_low | speed_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.95 | A800 | 511.208 | 0.95061 | 178040 | 1.06952 | 1.06507 | PASS |
| 1 | 0.95814 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_APPLICABLE |
| 1 | 0.97 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_APPLICABLE |
| 1.2 | 0.95 | A950 | 601.886 | 0.95763 | 516701 | 3.10391 | 3.0982 | PASS |
| 1.2 | 0.95814 | A950 | 601.886 | 0.96325 | 438944 | 3.33535 | 3.33148 | PASS |
| 1.2 | 0.97 | A950 | 601.886 | 0.97171 | 293910 | 2.6741 | 2.6706 | PASS |
| 1.5 | 0.95 | A1100 | 692.565 | 0.9566 | 608214 | 3.65365 | 3.63763 | PASS |
| 1.5 | 0.95814 | A1100 | 692.565 | 0.96851 | 481613 | 3.65957 | 3.6554 | PASS |
| 1.5 | 0.97 | A1100 | 692.565 | 0.97474 | 402824 | 3.66504 | 3.6613 | PASS |

## 固定对照

| a | b | target | a_recall | b_recall | a_over_b_speedup | speedup_low | targets_met |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A950_tc48_r128 | cuVS_individual_tc32_r0 | 0.95 | 0.95763 | 0.956904 | 3.10391 | 3.0982 | True |
| A950_tc64_r128 | cuVS_individual_tc32_r0 | 0.95814 | 0.96325 | 0.956904 | N/A | N/A | False |
| A950_tc96_r256 | cuVS_individual_tc48_r0 | 0.97 | 0.97171 | 0.969167 | N/A | N/A | False |

## 旧四门槛诊断（不作为本轮放宽显存的否决条件）

| config_id | recall | loss_pp | neighbor_ratio | resident_mib | old_four_gates |
| --- | --- | --- | --- | --- | --- |
| A800 | 0.92776 | 3.864 | 2.63316 | 511.208 | False |
| A950 | 0.94917 | 1.723 | 2.01247 | 601.886 | False |
| A1100 | 0.95769 | 0.871 | 0.890853 | 692.565 | False |
| B3 | 0.96134 | 0.506 | 0.306077 | 514.987 | False |

## 固定A索引：全部主目标独立速度通过

| config_id | resident_mib | resident_ratio | speedup_min | speedup_max |
| --- | --- | --- | --- | --- |
| A950 | 601.886 | 1.16013 | 2.6741 | 3.33535 |
| A1100 | 692.565 | 1.33491 | 3.65365 | 3.66504 |

## B模板额外价值（同显存上限、同目标）

| cap | target | A_point | B_point | B_over_A | low | status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.75 | 0.95 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.75 | 0.95814 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.75 | 0.97 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.9 | 0.95 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.9 | 0.95814 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 0.9 | 0.97 | N/A | N/A | N/A | N/A | INFEASIBLE |
| 1 | 0.95 | A800_tc256_r256 | B3_tc32_r128 | 2.88148 | 2.87056 | B_CLEAR_GAIN |
| 1 | 0.95814 | N/A | B3_tc32_r128 | N/A | N/A | B_BRIDGES_TARGET |
| 1 | 0.97 | N/A | B3_tc48_r128 | N/A | N/A | B_BRIDGES_TARGET |
| 1.2 | 0.95 | A950_tc48_r128 | B3_tc32_r128 | 0.992877 | 0.987387 | NO_CONFIRMED_B_GAIN |
| 1.2 | 0.95814 | A950_tc64_r128 | B3_tc32_r128 | 1.16876 | 1.16411 | B_CLEAR_GAIN |
| 1.2 | 0.97 | A950_tc96_r256 | B3_tc48_r128 | 1.35686 | 1.355 | B_CLEAR_GAIN |
| 1.5 | 0.95 | A1100_tc32_r128 | B3_tc32_r128 | 0.843486 | 0.839721 | NO_CONFIRMED_B_GAIN |
| 1.5 | 0.95814 | A1100_tc48_r128 | B3_tc32_r128 | 1.06521 | 1.06151 | B_CLEAR_GAIN |
| 1.5 | 0.97 | A1100_tc64_r128 | B3_tc48_r128 | 0.989999 | 0.988386 | NO_CONFIRMED_B_GAIN |

每条曲线固定编码，R择优明确标注；跨索引上限表与固定索引表分开。显存主列沿用P3查询所需index+ID映射口径，native保留的构建workspace另外列出，不隐藏进程分配。CUDA实际评分与完整FP32重构离线RMSE分列。全分区探测仍受local_k/Top-R约束。
