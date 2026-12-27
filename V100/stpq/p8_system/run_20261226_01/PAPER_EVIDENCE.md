# P8 可引用证据索引

以下材料只对应本次服务器、七个冻结划分及明确写出的扫描网格。N、Q、S、F 的定义见 METHOD.md。每个比值只在达到同一目标时计算。没有修改论文工作树。

|Section|可用陈述|表、图及原始记录|限定|
|---|---|---|---|
|3.1|相同探测数可能对应很不同的扫描行数，路由覆盖的提升伴随更多竞争向量|ROUTE_MATCH.csv、ROUTES.csv、figures/route_work.pdf|按行数上限匹配，离散点通常不完全相等|
|3.2|列表大小分布、批内复用、残差能量和 E1/E2 随分区变化|PARTITIONS.csv、各划分 ROUTE_F.json 及 ROUTE_Q.json、figures/partition.pdf|全库 Top10 ID 路由上界，不包含量化|
|3.3|相同 h×C 不保证 Stage 1 代价或最终质量相同|DEEP_EVENTS.csv、P76_DEEP.csv|CUDA 事件与历史工作点分开列，同分区实测有中尾段差异|
|3.4|高召回时头段过窄会在局部与全局候选截断阶段丢失真邻居|SAME_PARAMETERS.csv、FRONTIER_MAX.csv|三份 LAION 文件重划分不是三个独立外域|
|4.1|两级字节上限、伪查询、候选回放、每次部署仅一次完整编码|SELECTOR_LOCK.json、CALIBRATION.csv、各划分 BUILD_1.json、engine.py|无新阈值拟合，校准阶段会对局部候选编码|
|4.2|球面 b3 分配、更新和重排的时间边界|PARTITION_COST.csv、METHOD.md|异步重叠不能求和，等训练量诊断不能代替主系统|
|4.3|Tier 1 风险标志不能发现所有重建失败|HISTORICAL_STATES.csv、SHADOW.csv、SHADOW_RECHECK.json|历史暴露，影子诊断不影响正式选择|
|5.1|同批量同召回目标的四路配对结果|MAIN.csv、PAIRED.csv、tables/systems.tex、figures/paired.pdf|仅同期复测使用配对区间，缺目标不能计算比值|
|5.2|固定编码的观测 Pareto 前沿|GRID.csv、figures/frontiers.pdf|Q 发现曲线从 P7.6 汇总表继承，源档可能为 P7 或 P7.5，图只示召回至少 0.82 部分|
|5.3|一次完整建库和实际常驻显存比较|BUILD_TRIALS.csv、BUILD_SUMMARY.csv、MEMORY.csv、tables/build.tex、figures/build_memory.pdf|N 与 Q 标签可不同，构建峰值是采样值|
|5.4|重新建库的实际可达率、相对同分区小池的吞吐保持率|STABILITY.csv、REBUILD_75.csv、REBUILD_PAIRED.csv、figures/stability.pdf|五次固定 seed 重建，区分邻域和全网格，不称全局最优|
|5.5|原始图像顺序和文本增量工作流的阈值准确性及耗时|DEDUP_GRID.csv、DEDUP_TIMINGS.csv、DEDUP_MEMORY.csv、DEDUP_TARGETS.csv、tables/dedup.tex、figures/dedup.pdf|单库、跨集、原向量复核，三批共 10000 条，LAION 仅为观测前沿|
|5.6|其他公开基线覆盖与限制|AUX_GRID.csv、AUX_TARGETS.csv、DEDUP_HISTORICAL.csv|不同接口和历史运行无跨轮配对区间|

## 暂缺证据

- 无法证明球面分区在所有召回档和所有数据集均优于原生分区。固定宽度与重选宽度的对照不能单独识别每个算子的贡献。
- 未运行全量的 P7.6 120% 参考池，未证明跨分区的全局最优。P8 的迁移分母是同期 Q。
- 未验证新种子、在线插入、Q 内去重、人工语义质量或含 embedding 生成的全流程。NeMo 和 SemHash 历史结果不用于端到端配对倍率。
- 图表以配套 CSV 为准，TeX 为独立 tabular 片段。未经额外验证不应将候选路径写成生产默认。
