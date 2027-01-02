# 论文证据边界

## 正文建议

建议正文用 Fig1_retention 的两个面板和 strategy.tex 小表。图中分母为发现后锁定的回放池固定索引，数字来自本轮独立复测。Fail 表示严格 Recall 未达，色阶不代替数值。表中百分数只取达标目标的中位数，须与达标数并读。Min-Compute 与 CM-1 在这批状态同序。

可写入的观察是，四集首种子在单级 8 bit 上限下，单独最小化静态重构失真得到的四个 32 维头部切分在给定网格中未满足任何目标。经 SMQ 共享筛选后，任何受测打分策略选择的固定索引都能在事后工作点搜索中覆盖 6/6 目标。直接使用校准阶段点仅覆盖 3/6。这个对照支持联合考虑粗筛存活和精排失真，无法把全部差异归于 11 项模型。证据见 DISCOVERY、SUMMARY、STRATEGY_COMPARISON、STAGE_COVERAGE。

## 附录建议

- Fig2_history 和 Fig3_prediction 对应历史 P7.5 的 1,560 个 100% 档配置。只把旧分区记录用于模型诊断。多个网格点共享切分，不能视作独立重复。
- FEATURE_AUDIT、FEATURE_SECONDS、RANK_AUDIT、TRUE_FEASIBLE 给出权重、公式、接近候选的排序困难和真实可行集反事实。重点是 GIST 的误拒和 Cohere 的选型翻转。
- 20 个分区的决策一致率放附录。明确只有首种子评测真实吞吐。6 轮配对区间描述时间波动，无法覆盖测试集与种子迁移。

## 不支持或需保留的负结果

CM-11 在受控最小误差对照上没有表现出一致优势。在共同达标且点不同的 Cohere 上，它比 Min-Error 慢 3.69%。CM-5 和 CM-1 的直接点都没有通过六目标门槛。不能声称 11 项都必要、简化已无损、单项系数等于实测阶段时间或静态失真无用。扩大模型复杂度无本轮依据。原模型影响回放入围，受限池不代表完整候选空间。未在异构卡执行重标定，不能声称跨设备可迁移。

## Figure captions

1. **Query throughput relative to the fixed-index replay-pool reference.** Left, query parameters fixed by base-only calibration. Right, the same selected index after offline parameter search. Failed recall targets are marked explicitly. The reference is fixed before independent timing, so ratios may exceed 100%.
2. **Latency estimation on 1,560 historical configurations.** Median absolute percentage error and within-dataset Spearman correlation on the P7.5 native partition at the original 100% resident-memory limit.
3. **Predicted versus observed batch latency.** Each point represents one historical configuration. The models were fitted to synthetic workloads only. Dashed lines show identity on logarithmic axes.
