# SIFT小batch：64线程扫描验证

单卡V100、1M、batch1000、固定P0索引、独立query/cosine精确GT/k10。原版、当前v8 q32、v9 q32 64线程；后两者使用context。预热2次＋3×3，预处理均值＋完整pipeline均值；静态准备单列build/load，排除IO/传输/GT/JIT/build。

三预算消融9条，全25预算75条；反序复核15组，保留合并全部计时。ID/分数/Recall全部一致，0非法/重复ID。

候选/当前版全预算倍率：最小1.0271×、中位1.0712×、最大1.1200×，回退0档。接纳=True，最终配置`scan_v9_q32_t64`。原版累计中位2.906×，不能归因于本轮单一改动。

| Recall门槛 | 当前v8 QPS | 候选v9 QPS | 最终QPS | 历史CAGRA QPS | 最终/CAGRA实际Recall |
|---|---:|---:|---:|---:|---|
| ≥0.90 | 696.5k | 722.7k | 722.7k | 1328.2k | 0.90600/0.91750 |
| ≥0.95 | 610.1k | 645.0k | 645.0k | 895.0k | 0.95770/0.96360 |
| ≥0.98 | 476.4k | 510.3k | 510.3k | 574.8k | 0.98060/0.98730 |

context准备0.548ms、3.838MiB；原先已有，无新增静态缓存。未重测fresh build或baseline。

16项边界/同分/stream测试及memcheck、7项focus racecheck/synccheck、2项真实context组合及memcheck通过。默认reference、历史kernel保留。计时/源码/索引/GT/GPU/绘图来源审计见VALIDATION.json。

汇总仅更新SIFT小batch；其余Ours保留第8/9/10轮接纳结果。CAGRA等为历史数据，不能声明严格等Recall同场优势；逐panel SHA见PLOT_SOURCES.json。所有原始点保留，显示前沿不补造点，不外推Recall。

## 结论与后续

接纳`scan_v9_q32_t64`＋context用于SIFT1M/batch1000：相对同场v8 q32，25档QPS提升2.71%–12.00%，中位7.12%，0回退；累计原版中位2.906×。约.906/.9577/.9806的QPS分别722.7k/645.0k/510.3k。Recall上限.98670不变。其他场景未迁移v9，默认reference及所有历史实现保留。

此改动保持q32、D128、候选块16、shared12KiB和累加/稳定top10顺序，只调整扫描线程与协作装载分工：128→64线程、每线程4→8个uint32预取，生产寄存器96→124、stack/local0；诊断版129寄存器。本轮未采集v9硬件counter，不能将吞吐收益直接解释为实测occupancy提高。

SIFT小batch仍低于历史CAGRA曲线；门槛比较两者实际Recall不同，且baseline未同场复测。优化方向有效，但尚未达到超过CAGRA的目标。

下一优先级为任务整理融合：此前v8 profiling该阶段约.29ms。具体检查query/rank索引生成、排序后gather、unique_consecutive及前缀和的临时张量与主机等待，考虑固定2000簇的GPU计数/前缀和/分发。保持候选完整覆盖、每query簇rank和分数映射、簇内候选遍历顺序，新增准备开销全部计时。该方案尚未实现或测量，需独立正确性与性能网格确认；暂不盲目增加预取或改变top10算法。

## 源码修正及证据保留

首轮复核发现仅PROFILE分支输出计数器的循环被误改为8项，已修正为4项。生产PROFILE=false；尽管首轮sanitizer未报错，首轮计时仍不作为最终证据。初次源码/安全日志/计时保留在同级`20261011_sift_twowarp_precheck_archive/`，标记superseded，并有SHA清单。修正后重新编译，完整重跑16项正确性/memcheck、7项racecheck/synccheck、2项context集成/memcheck和全部性能网格。最终图表/选择只引用修正后的正式结果。
