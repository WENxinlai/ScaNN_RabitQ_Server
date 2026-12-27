# SpectraDedup / SMQ 论文主张清单

使用 SOURCE_MANIFEST.csv 的 claim、dataset、seed 和 row_key 回到原记录。P 指 P8.5 的 Y + V2-R + V5G Gather。N 指 cuVS 8-bit IVF-RaBitQ individual。历史 STPQ 文件保留原名。所有秒数、速率和验收以同源 CSV 未舍入值为准。

## 可写入摘要和引言

| 范围 | 有证据的表述 | 证据 |
|---|---|---|
| 四集，V100，完整批量，首种子 | 在 DEEP、DBpedia、Cohere 和 GIST 的六个共同召回目标下，P 的 GPU ANN 查询吞吐为 N 的 3.34–10.43 倍，四个索引均未超 N 的常驻字节。 | retention、build。MAIN 中 seed=100 的四集行，P_qps、N_qps、N_ratio、N_lo、bytes、B0。独立复测 |
| 同四集，五轮建库 | 从归一化底库在 GPU 就绪到可查询，包含自动选型。相对 N 的配对时间比中位数为 0.724–0.803，时间缩短 19.7%–27.6%。 | build。BUILD_PAIRS 逐轮 P_N，BUILD 的 P_N_median、saved_pct。四集各五对 |
| 两个已知 10K 跨集任务 | 在共同达到各任务的重复召回与 Precision 门槛后，复用索引的端到端耗时在 Cohere 和原序 LAION 上分别获得 3.20× 和 2.56× 加速。首次处理只有 Cohere 获益。 | dedup。DEDUP 的四条窗口记录，DEDUP_TRIALS 中 trial=1..5，主机输入至主机判定 |

以上数字必须保留数据集、批量与阶段限定。ANN 的比较单位是相同目标下的每秒查询数。去重的比较单位为同一批的耗时，包含候选验证。三项不能相乘。

## 需要限定条件

| 主张 | 限制与反例 | 证据 |
|---|---|---|
| 量化误差不足以决定目标扫描量 | 原 P8 全量球面 S101，同为 646970884 字节。192D 方案的两项误差更低，但最少平均扫描行数为另一方案的 5.28 倍。三段同时变化。 | equal_bytes。LAION_CASE 和 LAION_STAGES 的 S101、C=96/512、R=256，曲线观测 |
| 采样训练降低分区时间 | X/Y 四集分区中位数的等权均值从 1.500 到 0.853 秒。开发 2×2 共享首轮，原始分区三次记录包含首次长尾。P/F 的整段差异同时涉及分区和切分。 | train、build。DEVELOPMENT_2X2、FIXED_CONTROL、BUILD_PAIRS |
| 四集换种子后召回仍达标 | 四集 30/30 绝对达标，20/30 联合通过。留出 24/24 和 14/24。参考池包括 P，13/30 与赢家同点。跨种子测试覆盖不同参数范围。 | retention。REQUESTS_75、POOL、COVERAGE，联合条件为同分区固定参考的 90% |
| 参数迁移能漏掉合适的工作点 | DEEP 0.97、GIST 0.912 在 seed101 完整诊断中恢复，DEEP 0.95 仍低于门槛。三个参考切分均有变化。 | diagnostic。SEED_DIAG 的 full diagnostic 及 limited，SEED_BEST 为发现值 |
| 拒选时仍有实测可行对照 | LAION 七个拒选均有 224/64/224 的同分区达标参考。仅两例保存了与开发轨迹完全相同的状态。 | reject、retention。REJECTIONS 及 REQUESTS_75 的 REJECT，决策代码在 p7_6_budget/selector.py 的 Request.tier |
| 真实去重质量 | Cohere 采用验证集，LAION 在原顺序测试集上回顾性选点。真值为给定余弦规则。LAION 三个随机划分的 ANN 结果不能替代这项测试。 | dedup、legacy。DEDUP_DISCOVERY、DEDUP_TRIALS、LEGACY_P8_DEDUP |
| 历史原生分区 | P7.6 的 LAION 2.67–3.96× 仅指旧原生分区 V2 对 N 的九个对应目标。 | native。P76_NATIVE_ONLY，不参与 P8.5 主表 |
| 旧批量与列表复用 | 旧原生分区 LAION C=32、Cohere C=96，batch 1 到 10K，固定预算包含不同召回。QT32/QT16 整体 QPS 仅 1.021×、0.996×，1.912×、1.969× 为请求载荷模型比，未直接测 DRAM。 | batch。P8_AUX_HISTORY，对应 why_faster_than_cuvs 的 E1/E3，正反各 2 预热加 3×3 同步。原 FP16 分区图另见 old scanner，旧 LAION、SIFT、GIST，至多 100 轮 |

## 目前证据不足

- 五集统一稳定通过、所有种子保持 90% 吞吐、扩窗必然解决全部拒选。LAION 15 次建库中只完成 8 次，45 个目标只有 22 个达召回、20 个联合通过。
- 误差、段长、候选数量或训练量单独造成全部时间差。等字节对照不能用于给未同测的 SAQ 或 MRQ 排名。
- 完整系统显存不超过 N。ANN 索引不含去重核验底库，LAION 主动放宽预算。DEDUP_COST 分列主机、GPU 与实测峰值。
- 在所有数据集或冷启动下稳定获益，或证明真实语义标签质量。P8-5 旧版 18 个请求仅 10 个共同达标。两个已知案例不能代表全部请求。
- 不同轮次、不同辅助基线或不同测量边界的配对置信区间。无法从代表性案例推断所有失败可恢复。

## 推荐素材

| 位置 | 图与表 | 读者需要看到的分母 |
|---|---|---|
| Section 3 | figures/equal_bytes，tables/equal_bytes.tex，LAION_STAGES | 原 P8 全量，同分区同字节，0.97 目标及未达点 |
| Section 4 | figures/coverage、transfer，DEVELOPMENT_2X2，REJECTIONS | 训练量、两级预算与复核边界，展示七次拒选和同点 |
| Section 5 | figures/system、ann、dedup，tables/system.tex、build.tex、dedup.tex | 原生 individual，同召回门槛或同去重质量。建库表 P/N 为配对比，去重表 N/P 为时间加速比 |
| 附录 | figures/ann_appendix，tables/diagnostic.tex，SEED_BEST、POOL | Flat、IVF-PQ、CAGRA 历史协议与来源单列。诊断只看同实例配对，不更改主表 |

图注草稿见 CAPTIONS.md。用 README 的 redraw 命令从 CSV 重画。LaTeX 片段不改变任何论文文件。
