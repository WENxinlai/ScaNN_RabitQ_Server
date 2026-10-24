# 官方 NeMo 单簇候选覆盖率诊断

用户于2026-10-24明确批准实施上一轮提出的单簇覆盖率诊断。本轮为质量/机制诊断，不进行新的速度对比。

## 输入和分簇

- 三数据集历史S各1M；LAION/T2I使用`20261024_cross_set_ours_v1`的10000条原始Q，SIFT使用`20261024_sift_full10k_v1`的全部10000条Q。
- tau分别为.35/.55/.95；保留Q内重复，不插入S，不修改阈值。复用完整S精确参考并核对数据、ID和参考文件哈希。
- 沿用官方NeMo 1.3.0的S∪Q联合聚类：K=500/1000/2000/4000/8000，max_iter300、tol1e-4、random_state100、k-means||、n_init1、fit_data_fraction=None。
- 通过既有`make_workflow`和官方`_run_kmeans_stage`调用原始KMeans阶段，未改第三方源码。每配置只生成一次分区，不执行完整官方pairwise和删除流程。
- 官方聚类对输入再归一化；覆盖率比较使用双方共享的原始归一化FP32向量。分区文件校验每个S/Q ID恰出现一次，保存其标签数组、哈希、簇大小及来源文件哈希。

## 指标和验证

对每个q穷举其簇内的全部历史S，存在任意相似度>=tau的S即覆盖。分母是完整S参考中应删除的query数量。
全库top1在簇外时，同簇的其他达标S仍计为覆盖；禁止只用全库top1的簇标签估算覆盖率。

- 正例分为：簇内有匹配；所在簇无历史S；所在簇有S但达标对象全在簇外。
- 负例单列；同簇S覆盖不应产生参考负例命中，出现时停止并审查数值一致性。
- 记录全库top1在簇外但由另一个S达标的数量，以量化top1标签近似的偏差。
- 按source/id历史优先，另对同簇中更早的Q精确比较，统计潜在Q-Q误删及仅由Q-Q触发的正例删除。这是规则诊断，不能作为官方完整流程实测质量。
- 关闭TF32，FP32计算；同簇最高分距阈值<=1e-4时对该query的全部有效簇内候选做FP64核验。
- 每配置32条CPU FP64簇内穷举抽查；报告阶段对全部落盘S/Q witness用CPU FP64复算，核对ID、簇归属、阈值判定与汇总。
- 合成夹具覆盖：全库top1跨簇但次优匹配在簇内、Q-Q误删、无S簇、阈值等号，以及与官方pairwise函数的组合判定一致性。

## 执行与交付

在空闲GPU0串行运行，通过`run.sh`选择现有NeMo venv并调用`baseline/nemo_adapter/run.sh`。使用nohup独立会话、日志、PID和心跳。
输出到`V100/semantic_dedup_incremental/20261024_cluster_coverage_v1/`，交付逐Q证据、每簇计数、汇总表、PNG覆盖率图、环境源码哈希与审计。
大向量、官方分区及百万标签数组仅在忽略缓存；官方分区在提取标签/哈希后删除本次生成的副本，保留标签数组以复核。历史结果和缓存不改动。

该覆盖率仅描述本次固定分簇；S-only静态适配版、不同随机聚类及多簇搜索需要独立验证。本轮诊断耗时不作QPS、不与Ours端到端时间比较。

入口：`bash baseline/incremental_dedup/run.sh 0 prepare -B -m baseline.incremental_dedup.cluster_coverage --run /home/lwx/V100/semantic_dedup_incremental/20261024_cluster_coverage_v1`。
报告：`bash baseline/incremental_dedup/run.sh 0 prepare -B -m baseline.incremental_dedup.cluster_coverage_report --run /home/lwx/V100/semantic_dedup_incremental/20261024_cluster_coverage_v1`。
