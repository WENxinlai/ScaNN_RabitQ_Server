# SpectraDedup · SMQ 最终论文证据清单

## 可直接引用的限定结果

| 位置 | 可支持的表述 | 可查证据 |
|---|---|---|
| 方法 | 一个正有理平均码长上限约束三段有效载荷。8 bit/dim 对应尾段维度至少为头段的两倍。运行时无须预建 cuVS。 | ALGORITHM.md、METHOD.md、BUDGET_TESTS.csv、smq.py |
| 等价性 | 四集每集五次固定状态对照，原 Tier 1 与单级 8 位在候选顺序、决策、V5G 存储字段及重建后的 Top10 ID 一致。 | CANDIDATE_SPACE.csv、EQUIVALENCE.csv、各集 EQ 和 QUERY 检查点 |
| 完整建库 | 每集五轮，P/N 耗时比中位数 0.768–0.823，对应时间缩短 17.7%–23.2%。四集首种子常驻均小于 N，构建峰值均高于 N。 | BUILD_TRIALS.csv、BUILD_SUMMARY.csv、figures/build |
| 检索 | seed 100 的六个预选点均达各自绝对目标，P/N 同目标吞吐为 3.19–10.10 倍。查询批量、C/R/L 见表。 | QUERY_REGRESSION.csv、figures/query |
| 量化 | 四个 seed 100 索引通过 P9 表示和估计器核验。量化准备 B2 是本轮独立计时，误差、B1 纯编码及完整表示保留率沿用 P9。 | QUANT_REGRESSION.csv、figures/preparation、REUSE_MANIFEST.csv |
| 真实去重 | Cohere 1M×10K，余弦 ≥0.925，Precision ≥99.9%，重复召回 ≥95%。五轮相同质量约束下，冷启动 1.22 倍、复用索引 3.15 倍。均有 2,929.69 MiB GPU FP32 核验底库。 | DEDUP_REGRESSION.csv、DEDUP_TRIALS.csv、figures/dedup |

## 需要同时披露

- 四集的 30/30 召回和 20/30 联合达标来自 P8.5。联合判据使用同分区参考池的 90% 吞吐门槛。留出种子仅复核表示、ID 和命中，不能表述为 30 个工作点都完成了本轮独立测时。
- 单级位宽不保证任意数据集的常驻字节小于 cuVS。历史折模型由两档显存预算的训练折结果选出。DBpedia 保留 η=0.90，独立统一 η=0.95 对照中四个种子改选，八个变化工作点均未达到旧召回目标。见 THRESHOLD_DIAGNOSTIC.csv 和 THRESHOLD_POINTS.csv。
- P8 全量球面分区 LAION S101 的 5.28 倍扫描量差来自 Final Evidence 的 LAION_CASE.csv。它支持等码长切分影响访问量的论点，未验证新选择器能自动复现该优势。P9.5 的 LAION 六次请求有五次拒选，其余一次三个预锁点均未达。旧原顺序去重走 Tier 2，本轮未测。
- 当前与历史轮次只作描述性比较。DEEP 0.97 的查询吞吐比旧轮低 5.84%，Cohere 去重冷、热中位时间分别增加 4.45% 和 2.49%。无法从未配对数据分离测量变化与算法开销。五轮区间受样本数限制。
- 新版 Cohere 去重有 98 个漏检，cuVS 有 43–53 个漏检。两者都过线，未证明检索或去重质量相同。不能外推不同阈值、主机核验或其他数据集的去重收益。

## 当前证据不支持

不支持所有数据集和种子统一阈值、任意位宽的性能外推、五集全部成功、单预算本身导致整套系统加速、消除校准开销，或完全脱离现有 CUDA 扩展和运行环境的可移植性。未做新参数搜索。
