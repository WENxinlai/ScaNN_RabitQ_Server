# P5-Lite：一次前缀校准自动切分

本轮仅验证方案二。主方法不做候选量化回放、不建立成本模型、不逐候选建库选型；正式参考网格与额外诊断单独计费。所有负结果保留。

## 结论先行

- 固定主规则在 DEEP-256 / DBpedia / Cohere / GIST 选择一套切分；两档预算均选择相同配置。LAION 三个随机划分在两档预算全部拒选，不能支持五集稳定通用。
- LAION 224D 的条件 Coverage 未达 99%，256D 达标但超过 120% 常驻上限；未提高预算或改用敏感性赢家。
- 共享前缀与生产粗筛逐宽验证的 Coverage 差为 0.00 pp。这里的 Coverage 是探测簇内近邻保留率，不能作为全库 Recall。
- 吞吐和成本结论以下表本轮独立配对测量为准；没有把离线代理转成 QPS。

- 两档预算下，DEEP-256、DBpedia、GIST通过90%吞吐保持率；Cohere约88.66%未通过，LAION三划分全部拒选。以数据集为单位，方案本轮仅3/5通过，不能称为稳定通用分配器。
## 自动选择与逐预算验收

| dataset | budget_percent | dims | average_bits | resident_mib | calibration_coverage | method_status | minimum_retention |
|---|---|---|---|---|---|---|---|
| DEEP256 | 100 | [64, 64, 128] | 8.000 | 269.247 | 0.99766 | PASS | 1.000 |
| DEEP256 | 120 | [64, 64, 128] | 8.000 | 269.247 | 0.99766 | PASS | 0.914 |
| DBPEDIA | 100 | [224, 864, 448] | 8.000 | 1506.978 | 0.99531 | PASS | 0.907 |
| DBPEDIA | 120 | [224, 864, 448] | 8.000 | 1506.978 | 0.99531 | PASS | 0.907 |
| COHERE | 100 | [160, 288, 320] | 8.000 | 763.435 | 0.99414 | FAIL | 0.887 |
| COHERE | 120 | [160, 288, 320] | 8.000 | 763.435 | 0.99414 | FAIL | 0.887 |
| GIST | 100 | [128, 576, 256] | 8.000 | 949.261 | 0.99414 | PASS | 0.982 |
| GIST | 120 | [128, 576, 256] | 8.000 | 949.261 | 0.99414 | PASS | 0.982 |
| LAION_S100 | 100 | — | — | — | — | REJECT | — |
| LAION_S100 | 120 | — | — | — | — | REJECT | — |
| LAION_S101 | 100 | — | — | — | — | REJECT | — |
| LAION_S101 | 120 | — | — | — | — | REJECT | — |
| LAION_S102 | 100 | — | — | — | — | REJECT | — |
| LAION_S102 | 120 | — | — | — | — | REJECT | — |

## 同目标独立配对复测

| dataset | budget_percent | target | auto_recall | auto_qps | oracle_qps | retention | speed_vs_native | method_status |
|---|---|---|---|---|---|---|---|---|
| DEEP256 | 100 | 0.95000 | 0.95490 | 465358.765 | 465358.765 | 1.000 | 4.233 | PASS |
| DEEP256 | 100 | 0.97000 | 0.97260 | 376340.217 | 376340.217 | 1.000 | 3.866 | PASS |
| DEEP256 | 120 | 0.95000 | 0.95490 | 465358.765 | 500053.203 | 0.931 | 4.233 | PASS |
| DEEP256 | 120 | 0.97000 | 0.97260 | 376340.217 | 411691.932 | 0.914 | 3.866 | PASS |
| DBPEDIA | 100 | 0.95000 | 0.95100 | 169731.668 | 166429.060 | 1.020 | 7.493 | PASS |
| DBPEDIA | 100 | 0.97000 | 0.97660 | 101315.786 | 111642.806 | 0.907 | 9.021 | PASS |
| DBPEDIA | 120 | 0.95000 | 0.95100 | 169731.668 | 166429.060 | 1.020 | 7.493 | PASS |
| DBPEDIA | 120 | 0.97000 | 0.97660 | 101315.786 | 111642.806 | 0.907 | 9.021 | PASS |
| COHERE | 100 | 0.96517 | 0.97079 | 299682.690 | 338013.914 | 0.887 | 5.506 | FAIL_THROUGHPUT |
| COHERE | 120 | 0.96517 | 0.97079 | 299682.690 | 338013.914 | 0.887 | 5.506 | FAIL_THROUGHPUT |
| GIST | 100 | 0.91200 | 0.92790 | 356989.141 | 363459.044 | 0.982 | 11.242 | PASS |
| GIST | 120 | 0.91200 | 0.92790 | 356989.141 | 363459.044 | 0.982 | 11.242 | PASS |
| LAION_S100 | 100 | 0.95000 | — | — | — | — | — | REJECT |
| LAION_S100 | 100 | 0.95814 | — | — | — | — | — | REJECT |
| LAION_S100 | 100 | 0.97000 | — | — | — | — | — | REJECT |
| LAION_S100 | 120 | 0.95000 | — | — | 519454.777 | — | — | REJECT |
| LAION_S100 | 120 | 0.95814 | — | — | 438512.189 | — | — | REJECT |
| LAION_S100 | 120 | 0.97000 | — | — | 293469.771 | — | — | REJECT |
| LAION_S101 | 100 | 0.95000 | — | — | — | — | — | REJECT |
| LAION_S101 | 100 | 0.95814 | — | — | — | — | — | REJECT |
| LAION_S101 | 100 | 0.97000 | — | — | — | — | — | REJECT |
| LAION_S101 | 120 | 0.95000 | — | — | 518085.599 | — | — | REJECT |
| LAION_S101 | 120 | 0.95814 | — | — | 437844.742 | — | — | REJECT |
| LAION_S101 | 120 | 0.97000 | — | — | 292595.887 | — | — | REJECT |
| LAION_S102 | 100 | 0.95000 | — | — | — | — | — | REJECT |
| LAION_S102 | 100 | 0.95814 | — | — | — | — | — | REJECT |
| LAION_S102 | 100 | 0.97000 | — | — | — | — | — | REJECT |
| LAION_S102 | 120 | 0.95000 | — | — | 519816.908 | — | — | REJECT |
| LAION_S102 | 120 | 0.95814 | — | — | 438390.297 | — | — | REJECT |
| LAION_S102 | 120 | 0.97000 | — | — | 293301.161 | — | — | REJECT |

完整速度与质量95%置信区间见 TARGET_COMPARISON.csv/JSON。同一自动点和Oracle点相同的比较复用同一观测，不伪造两个独立样本。保持率大于100%表示自动点快于曲线阶段锁定的参考点；不宣称超过当前硬件下的全局最优。

### 同目标的存储成本

| dataset | budget_percent | target | auto_config | resident_mib | oracle_config | oracle_resident_mib | native_resident_mib |
|---|---|---|---|---|---|---|---|
| DEEP256 | 100 | 0.95000 | A_64_64_128 | 269.247 | A_64_64_128 | 269.247 | 276.922 |
| DEEP256 | 100 | 0.97000 | A_64_64_128 | 269.247 | A_64_64_128 | 269.247 | 276.922 |
| DEEP256 | 120 | 0.95000 | A_64_64_128 | 269.247 | A_96_64_96 | 315.024 | 276.922 |
| DEEP256 | 120 | 0.97000 | A_64_64_128 | 269.247 | A_96_64_96 | 315.024 | 276.922 |
| DBPEDIA | 100 | 0.95000 | A_224_864_448 | 1506.978 | A_192_576_768 | 1324.056 | 1514.646 |
| DBPEDIA | 100 | 0.97000 | A_224_864_448 | 1506.978 | A_192_576_768 | 1324.056 | 1514.646 |
| DBPEDIA | 120 | 0.95000 | A_224_864_448 | 1506.978 | A_192_576_768 | 1324.056 | 1514.646 |
| DBPEDIA | 120 | 0.97000 | A_224_864_448 | 1506.978 | A_192_576_768 | 1324.056 | 1514.646 |
| COHERE | 100 | 0.96517 | A_160_288_320 | 763.435 | A_192_192_384 | 763.435 | 771.110 |
| COHERE | 120 | 0.96517 | A_160_288_320 | 763.435 | A_192_192_384 | 763.435 | 771.110 |
| GIST | 100 | 0.91200 | A_128_576_256 | 949.261 | A_96_640_224 | 934.003 | 956.936 |
| GIST | 120 | 0.91200 | A_128_576_256 | 949.261 | A_96_640_224 | 934.003 | 956.936 |
| LAION_S100 | 100 | 0.95000 | — | — | — | — | 518.811 |
| LAION_S100 | 100 | 0.95814 | — | — | — | — | 518.811 |
| LAION_S100 | 100 | 0.97000 | — | — | — | — | 518.811 |
| LAION_S100 | 120 | 0.95000 | — | — | A_224_32_256 | 601.886 | 518.811 |
| LAION_S100 | 120 | 0.95814 | — | — | A_224_32_256 | 601.886 | 518.811 |
| LAION_S100 | 120 | 0.97000 | — | — | A_224_32_256 | 601.886 | 518.811 |
| LAION_S101 | 100 | 0.95000 | — | — | — | — | 518.811 |
| LAION_S101 | 100 | 0.95814 | — | — | — | — | 518.811 |
| LAION_S101 | 100 | 0.97000 | — | — | — | — | 518.811 |
| LAION_S101 | 120 | 0.95000 | — | — | A_224_32_256 | 601.886 | 518.811 |
| LAION_S101 | 120 | 0.95814 | — | — | A_224_32_256 | 601.886 | 518.811 |
| LAION_S101 | 120 | 0.97000 | — | — | A_224_32_256 | 601.886 | 518.811 |
| LAION_S102 | 100 | 0.95000 | — | — | — | — | 518.811 |
| LAION_S102 | 100 | 0.95814 | — | — | — | — | 518.811 |
| LAION_S102 | 100 | 0.97000 | — | — | — | — | 518.811 |
| LAION_S102 | 120 | 0.95000 | — | — | A_224_32_256 | 601.886 | 518.811 |
| LAION_S102 | 120 | 0.95814 | — | — | A_224_32_256 | 601.886 | 518.811 |
| LAION_S102 | 120 | 0.97000 | — | — | A_224_32_256 | 601.886 | 518.811 |

主规则先取最小达标h，再尽量填满其默认8-bit码字预算，不主动搜索更低码长的近似最优索引。100%和120%预算选择相同并不代表已充分利用放宽预算，也不能宣称获得最大显存节省。上表明确列出相同目标下参考索引可能更省空间的情况。

## 建库额外成本

| dataset | manual_cached_s | auto_cached_s | extra_s | calibration_s | cached_overhead_percent | state |
|---|---|---|---|---|---|---|
| DEEP256 | 4.840 | 6.651 | 1.808 | 1.981 | 41.064 | MEASURED |
| DBPEDIA | 12.736 | 14.489 | 1.725 | 1.739 | 13.512 | MEASURED |
| COHERE | 6.405 | 7.997 | 1.592 | 1.586 | 24.853 | MEASURED |
| GIST | 8.326 | 10.175 | 1.729 | 1.743 | 20.465 | MEASURED |
| LAION_S100 | — | — | 1.546 | 1.546 | — | REJECT_NO_INDEX |
| LAION_S101 | — | — | 1.545 | 1.545 | — | REJECT_NO_INDEX |
| LAION_S102 | — | — | 1.597 | 1.597 | — | REJECT_NO_INDEX |

1次完整预热与5次正式配对；自动路径每次只有1次完整编码。相同切分的手动/自动索引逐张量内容一致。拒选不构造替代索引。缓存分区/PCA后的增量为实测。

**准备成本边界：**旧只读原生导出接口包含fast RaBitQ编码，原记录保留在PREPARATION_COST.json，不充当纯分区时间。本轮新目录的独立调用器使用相同seed137采样、20轮balanced fit/predict和256点/簇采样上限，在量化前返回；PURE_PREPARATION_COST.json给出1预热+5正式的纯分区与100K残差PCA耗时。没有修改cuVS或替换冻结输入。

含准备阶段的手动/自动合计见BUILD_COST_SUMMARY.csv的component_sum列，是独立分项中位数之和，并非一次从零端到端wall-clock。完整建库增量百分比也明确为分项估计；缓存输入下的手动/自动对照与额外秒数则是直接配对实测。

### 校准分项

| dataset | phase | seconds_median |
|---|---|---|
| DEEP256 | sampling_s | 0.001 |
| DEEP256 | routing_s | 0.001 |
| DEEP256 | probe_exact_gt_s | 1.801 |
| DEEP256 | prefix_projection_bias_s | 0.073 |
| DEEP256 | shared_prefix_scan_s | 0.100 |
| DEEP256 | top_r_s | 0.002 |
| DEEP256 | result_transfer_s | 0.000 |
| DEEP256 | budget_decision_s | 0.000 |
| DBPEDIA | sampling_s | 0.001 |
| DBPEDIA | routing_s | 0.001 |
| DBPEDIA | probe_exact_gt_s | 1.317 |
| DBPEDIA | prefix_projection_bias_s | 0.283 |
| DBPEDIA | shared_prefix_scan_s | 0.137 |
| DBPEDIA | top_r_s | 0.003 |
| DBPEDIA | result_transfer_s | 0.000 |
| DBPEDIA | budget_decision_s | 0.000 |
| COHERE | sampling_s | 0.001 |
| COHERE | routing_s | 0.001 |
| COHERE | probe_exact_gt_s | 1.297 |
| COHERE | prefix_projection_bias_s | 0.163 |
| COHERE | shared_prefix_scan_s | 0.122 |
| COHERE | top_r_s | 0.003 |
| COHERE | result_transfer_s | 0.000 |
| COHERE | budget_decision_s | 0.000 |
| GIST | sampling_s | 0.001 |
| GIST | routing_s | 0.001 |
| GIST | probe_exact_gt_s | 1.507 |
| GIST | prefix_projection_bias_s | 0.196 |
| GIST | shared_prefix_scan_s | 0.037 |
| GIST | top_r_s | 0.002 |
| GIST | result_transfer_s | 0.000 |
| GIST | budget_decision_s | 0.000 |

## 协议与公平参考

- 所有7个base-only选择先于任何正式query/GT读取完成并写入ALL_SELECTIONS_LOCK。选型只使用底库、固定分区、未中心化二阶矩PCA及预算。
- 原始ID自身在GT和每级Top-K前排除，其他重复保留。GIST零向量沿用历史协议。
- 显存按真实GPU storage去重，包括码字/scale/偏置/P′/中心/映射；临时校准头段不是常驻索引。
- P4数据复用P4的mode0 beta_delta路径；Cohere/GIST复用P1/P2冻结的shape-based生产/数值补偿路径，见QUERY_PATH_LOCK。未修改查询核。
- 参考池预先冻结、并入自动切分去重。有限网格完整性见下表；历史曲线只用于发现与锁定参考赢家，正式速度比全部来自同卡P5独立交错复测。
- 固定索引Oracle最大化跨目标最差保持率，跨索引逐目标上界单列在WINNER_LOCK。它仍是有限实测网格参考，不代表连续切分或当前整网格重测的绝对最优。

| dataset | execution | grid_points | grid_expected | measured_points | archived_points | paired_retest_points | prefix_production | max_coverage_difference_pp | cost |
|---|---|---|---|---|---|---|---|---|---|
| DEEP256 | PASS | 383 | 383 | 0 | 383 | 9 | PASS | 0.00000 | PASS |
| DBPEDIA | PASS | 383 | 383 | 51 | 332 | 8 | PASS | 0.00000 | PASS |
| COHERE | PASS | 494 | 494 | 446 | 48 | 5 | PASS | 0.00000 | PASS |
| GIST | PASS | 944 | 944 | 842 | 102 | 5 | PASS | 0.00000 | PASS |
| LAION_S100 | PASS | 101 | 101 | 0 | 101 | 7 | PASS | 0.00000 | PASS |
| LAION_S101 | PASS | 101 | 101 | 0 | 101 | 7 | PASS | 0.00000 | PASS |
| LAION_S102 | PASS | 101 | 101 | 0 | 101 | 7 | PASS | 0.00000 | PASS |

## 固定校准参数的正式表现

| dataset | config_id | recall | qps | target_passes |
|---|---|---|---|---|
| DEEP256 | A_64_64_128 | 0.96650 | 411132.247 | {'0.95': True, '0.97': False} |
| DBPEDIA | A_224_864_448 | 0.93560 | 196672.458 | {'0.95': False, '0.97': False} |
| COHERE | A_160_288_320 | 0.94532 | 447673.211 | {'0.96517': False} |
| GIST | A_128_576_256 | 0.91220 | 332787.522 | {'0.912': True} |

上表固定 top_c/R=64/128；主吞吐表允许在预先声明的查询网格中择优，两者不能混为自动选择查询预算。

OLD_QUALITY_DIAGNOSTICS.csv保留旧8-bit/误差诊断；例如DEEP自动点的近邻RMSE为原生参考约1.1595倍，并未通过旧RMSE门槛。本轮按用户冻结的绝对Recall与吞吐保持率验收，不把旧门槛改写为已通过。TARGET_COMPARISON.csv同时列出各胜出点相对同top_c的Full FP16召回损失，不能把本轮PASS等同于旧≤0.20pp协议PASS。

## 额外诊断与失败归因

各划分 diagnostics/ 下记录生产候选ID重合率、全库伪GT与路由条件存活率、128/512、seed42/2026、γ=.995和两组预算的单因素结果。它们未反馈给主选型。正式64/128与扫参后的效果分开保存在曲线及复测表中。

**独立GT诊断修正：**全库伪查询GT的稳定并列审计发现GIST有2/256条查询的边界ID发生变化。原文件保留，汇总优先使用GLOBAL_GT_DIAGNOSTIC_TIE_SAFE.csv。主方法的簇内GT已按稳定并列规则计算，主选择不变；正式归档query/GT也没有修改。

**DEEP历史导入修复：**首次导入仅匹配三段维度，导致同切分的B模板覆盖两组A模板的102个历史记录。独立复测的Recall差异揭示了问题。已改为同时核验模板、位宽、切分和存储；错误发现表与复测全部封存于attempts/history_template_identity，不进入最终统计。自动选择没有变化。原卡被外部任务使用后，DEEP整组正确复测与成本对照重新在空闲GPU0完成，未混用两个设备的时延。

同一身份审计还发现Cohere的9个历史B记录与A候选共享维度。仅暂停本轮Cohere worker并在同GPU3断点续跑，补测这9个正确A点；已保存的其他真实时段不丢弃。暂停前快照保留，未改动历史P1/P2/P4原文件。

**GIST原生零向量合并修复：**从无零向量的P4路径复用包装器时遗漏了平方L2距离到内积的转换，导致10条零向量错误排在非零候选之前。已恢复P2冻结公式1−dist/2，保留错误的13点和初次复测于attempts/native_zero_score；同GPU4重测原生13点、重新锁定并独立配对。STPQ与FP16有效原始曲线不重跑。该问题属于实现错误，不是RaBitQ质量失败。

**候选对齐：**54个宽度的平均Coverage差均为0 pp，但不宣称候选ID逐位相同。平均ID重合率最低99.993896%，单条查询最低98.4375%；原始逐宽值见CALIBRATION_DIAGNOSTICS.csv。

**省掉全库GT不等于当前实现一定更快：**CALIBRATION_DIAGNOSTICS.csv同时记录实际探测向量对数、投影并集大小、逻辑乘加量、簇内GT与独立全库GT耗时。当前按簇的小矩阵循环包含Python调度和大量kernel启动；全库分块大GEMM可能更快。这是实测实现开销，不能仅凭计算量减少宣称提速，未据此升级选型方案。

256条伪查询的探测簇并集覆盖约98%–100%的底库；少量伪查询并不意味着只投影少量底库行。共享前缀扫描节省了逐宽重复扫描，但仍需准备该并集的FP16头段和偏置。表中score FMA与投影FMA分别标为逻辑工作量，不是硬件计数器，也没有转换为QPS。

LAION在h=224时，S100/101/102的Coverage分别为98.7500%/98.7891%/98.8672%；h=256则为99.6094%/99.5313%/99.6875%。后者最小合法256/32/224按字节公式需647.23 MiB，即原生RaBitQ的124.75%，超过预设120%。这里只做失败原因的存储计算，未构建、测速或提高正式预算。敏感性中部分seed/样本数能够选择224D，属于阈值附近的不稳定性证据，不替换主结果。

Cohere的160D自动点在top_c/R=96/128时Recall为0.96223，Coverage为0.96302；192D参考点同预算为0.96651/0.96751，能够达标。自动点需增加到128个簇才达到0.97079，最终吞吐保持率88.66%（95% CI约88.60%–88.87%）。这说明最小校准达标宽度不一定对应最优的最终查询工作量。它仍快于同目标cuVS，但这不能替代90%参考吞吐验收。

### 独立准备成本（不混充完整建库实测）

| dataset | pure_partition_s | pca_fit_s | native_partition_and_fast_export_build_s | status |
|---|---|---|---|---|
| DEEP256 | 0.511 | 0.013 | 0.689 | PURE_PREPARATION_MEASURED_SEPARATELY |
| DBPEDIA | 2.360 | 0.123 | 3.050 | PURE_PREPARATION_MEASURED_SEPARATELY |
| COHERE | 1.149 | 0.041 | 1.429 | PURE_PREPARATION_MEASURED_SEPARATELY |
| GIST | 1.407 | 0.056 | 1.777 | PURE_PREPARATION_MEASURED_SEPARATELY |

| dataset | manual_with_preparation_component_sum_s | auto_with_preparation_component_sum_s | full_component_overhead_percent | full_build_overhead_status |
|---|---|---|---|---|
| DEEP256 | 5.364 | 7.174 | 33.711 | COMPONENT_SUM_ESTIMATE_NOT_SINGLE_END_TO_END_MEASUREMENT |
| DBPEDIA | 15.219 | 16.972 | 11.333 | COMPONENT_SUM_ESTIMATE_NOT_SINGLE_END_TO_END_MEASUREMENT |
| COHERE | 7.594 | 9.186 | 20.960 | COMPONENT_SUM_ESTIMATE_NOT_SINGLE_END_TO_END_MEASUREMENT |
| GIST | 9.789 | 11.638 | 17.658 | COMPONENT_SUM_ESTIMATE_NOT_SINGLE_END_TO_END_MEASUREMENT |
| LAION_S100 | — | — | — | — |
| LAION_S101 | — | — | — | — |
| LAION_S102 | — | — | — | — |

## 资源与清理

按用户精确授权清理7个DEEP-96二进制缓存（0.375 GiB）和83个旧语义去重缓存（21.216 GiB）。未删除DEEP-256、未批准的GIST/分区副本或任何历史报告。逐文件SHA、所有者、链接与lsof审计位于disk/。无额外底库副本或完整量化索引落盘。

## 图与复现

figures/COVERAGE_D1.png、FIXED_INDEX_QPS_RECALL.png、THROUGHPUT_RETENTION.png、EXTRA_BUILD_COST.png；相同名称PDF按本轮用户要求输出。命令见README及RUN_COMMANDS.md。

## 是否继续采用方案二

应保留为有明确拒选机制的轻量切分方案，而非已验证的跨数据集默认分配器。LAION在固定门槛与预算下全部拒选，已足以否定本轮“所有数据集稳定通过”的强结论。其他数据集的逐目标吞吐与建库成本是否达标按上表独立判断，不据正式结果回调γ、预算或D1。
