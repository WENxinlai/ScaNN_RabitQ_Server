# SIFT小batch：GPU任务整理融合验证

单卡V100、1M、batch1000、固定P0索引、独立query/cosine精确GT/k10。原版、当前v9原整理、新v9计数/前缀和/分发；后两者使用context。预热2次＋3×3，预处理均值＋完整pipeline均值；静态准备单列build/load，排除IO/传输/GT/JIT/build。

三预算消融9条，全25预算75条；反序复核17组，保留合并全部计时。ID/分数/Recall全部一致，0非法/重复ID。

候选/当前版全预算倍率：最小1.0404×、中位1.1973×、最大1.3450×，回退0档。接纳=True，最终配置`scan_v9_q32_t64_histogram`。原版累计中位3.348×，不能归因于本轮单一改动。

| Recall门槛 | 当前v9 QPS | 融合整理 QPS | 最终QPS | 历史CAGRA QPS | 最终/CAGRA实际Recall |
|---|---:|---:|---:|---:|---|
| ≥0.90 | 663.9k | 892.9k | 892.9k | 1328.2k | 0.90600/0.91750 |
| ≥0.95 | 643.1k | 795.0k | 795.0k | 895.0k | 0.95770/0.96360 |
| ≥0.98 | 482.0k | 588.6k | 588.6k | 574.8k | 0.98060/0.98730 |

context准备0.627ms、3.838MiB；原先已有，无新增静态缓存。未重测fresh build或baseline。

28项任务覆盖/边界/同分/stream/context测试及memcheck、7项focus racecheck/synccheck通过。默认reference、历史kernel保留。计时/源码/索引/GT/GPU/绘图来源审计见VALIDATION.json。

汇总仅更新SIFT小batch；其余Ours保留第8/9/10轮接纳结果。CAGRA等为历史数据，不能声明严格等Recall同场优势；逐panel SHA见PLOT_SOURCES.json。所有原始点保留，显示前沿不补造点，不外推Recall。

## 实现与结论边界

原流程将query选择的簇展开，生成query/rank数组，再sort、gather和unique_consecutive。本轮使用三个CUDA kernel：簇计数、固定大小前缀和、一次分发query/rank/粗分数。所有2000个簇有显式offset，空簇不产生扫描任务；不需要把有效簇个数读回CPU。工作区每次查询申请并计时，没有把动态准备缓存成免费成本。

原子分发可能改变同簇query之间的排列；各query仍写回原来的簇rank位置，候选遍历、评分累加和同分规则不变。扫描CUDA未修改。全索引/全部预算实际输出逐位核对通过；收益来自整条任务准备路径及其任务排列变化，本轮未用counter单独分离各项贡献。

接纳配置为`RABITQ_QUERY_BACKEND=scan_v9_q32_t64`、`RABITQ_QUERY_ROUTING=histogram`并传入既有context。结果文件中的`scan_v9_q32_t64_histogram`是组合标签，不是单独的扫描backend名称。默认两个环境变量均为reference；原路径与历史kernel保留。当前路由实现要求CUDA连续int32簇ID/float32粗分数、k10、1至2048簇，只在SIFT1M/batch1000正式验证。

Recall上限仍为0.98670。约.95时795.0k QPS，历史CAGRA为895.0k且实际Recall更高；约.98门槛新版本588.6k、历史CAGRA574.8k，但两者实际Recall为.98060/.98730。因此SIFT小batch已缩小差距，仍不能声称整体超过CAGRA。此前各轮绝对QPS有波动，本轮收益以同场配对结果为准。

下一步建议先确认范围后，将相同路由用于SIFT大batch和LAION两batch验证，再针对SIFT小batch剩余扫描/稳定top10开销做定点诊断。更大batch的原子冲突与任务排列可能改变收益，不能自动迁移本轮结论；CAGRA同场重测用于最终确认相对优势。
