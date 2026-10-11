## 结论与后续

接纳`scan_v9_q32_t64`＋context用于SIFT1M/batch1000：相对同场v8 q32，25档QPS提升2.71%–12.00%，中位7.12%，0回退；累计原版中位2.906×。约.906/.9577/.9806的QPS分别722.7k/645.0k/510.3k。Recall上限.98670不变。其他场景未迁移v9，默认reference及所有历史实现保留。

此改动保持q32、D128、候选块16、shared12KiB和累加/稳定top10顺序，只调整扫描线程与协作装载分工：128→64线程、每线程4→8个uint32预取，生产寄存器96→124、stack/local0；诊断版129寄存器。本轮未采集v9硬件counter，不能将吞吐收益直接解释为实测occupancy提高。

SIFT小batch仍低于历史CAGRA曲线；门槛比较两者实际Recall不同，且baseline未同场复测。优化方向有效，但尚未达到超过CAGRA的目标。

下一优先级为任务整理融合：此前v8 profiling该阶段约.29ms。具体检查query/rank索引生成、排序后gather、unique_consecutive及前缀和的临时张量与主机等待，考虑固定2000簇的GPU计数/前缀和/分发。保持候选完整覆盖、每query簇rank和分数映射、簇内候选遍历顺序，新增准备开销全部计时。该方案尚未实现或测量，需独立正确性与性能网格确认；暂不盲目增加预取或改变top10算法。

## 源码修正及证据保留

首轮复核发现仅PROFILE分支输出计数器的循环被误改为8项，已修正为4项。生产PROFILE=false；尽管首轮sanitizer未报错，首轮计时仍不作为最终证据。初次源码/安全日志/计时保留在同级`20261011_sift_twowarp_precheck_archive/`，标记superseded，并有SHA清单。修正后重新编译，完整重跑16项正确性/memcheck、7项racecheck/synccheck、2项context集成/memcheck和全部性能网格。最终图表/选择只引用修正后的正式结果。
