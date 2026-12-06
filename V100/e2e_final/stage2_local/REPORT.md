# 阶段2本地三数据集：进度与结果

按 FINAL_STAGE2_PROTOCOL.md 执行；尚无 RESULT 的配置不代表已完成。

## 2A 分区

|数据集|方法|分区时间 mean ± sd (s)|正式次数|
|---|---|---:|---:|
|GIST|balanced|10.7841 ± 0.2050|3|
|GIST|cg3|7.1563 ± 0.0580|3|
|GIST|ordinary|6.9650 ± 0.0046|3|
|GIST|spherical_f05|3.6518 ± 0.0020|3|
|GIST|spherical_f1|6.9974 ± 0.0729|3|
|LAION|balanced|6.1489 ± 0.1146|3|
|LAION|cg3|4.1305 ± 0.1506|3|
|LAION|emeans|1.5378 ± 0.0041|3|
|LAION|faiss_f05|7.4401 ± 0.1812|3|
|LAION|faiss_f1|13.1754 ± 0.3961|3|
|LAION|ordinary|4.1075 ± 0.0926|3|
|LAION|spherical_f05|2.1050 ± 0.0041|3|
|LAION|spherical_f1|4.0130 ± 0.0029|3|
|SIFT|balanced|2.2362 ± 0.1745|3|
|SIFT|cg3|1.3205 ± 0.1407|3|
|SIFT|emeans|0.5677 ± 0.0064|3|
|SIFT|faiss_f05|2.6473 ± 0.0249|3|
|SIFT|faiss_f1|4.3539 ± 0.0792|3|
|SIFT|ordinary|1.4185 ± 0.1355|3|
|SIFT|spherical_f05|0.7629 ± 0.0935|3|
|SIFT|spherical_f1|1.2376 ± 0.0180|3|

分区质量与均衡见 PARTITION_QUALITY.csv / PARTITION_SUMMARY.csv；达标扫描量见 PARTITION_TARGET_SCAN.csv（同一预算三次构建均达标，无插值）。

## 2B 全链路

|数据集|方法|batch|目标Recall|实测Recall|QPS|
|---|---|---:|---:|---:|---:|

## 2B 完整建库与常驻量

|数据集|方法|完整建库 mean ± sd (s)|常驻 MiB|常驻口径|
|---|---|---:|---:|---|

SIFT：Ours 与同分区 FP16 使用相同回退路径，共享一份查询结果。
Faiss：内部CPU更新与CPU/GPU搬运计时；显存峰值需结合GPU_MONITOR采样，Torch计数器不覆盖Faiss原生分配。
原生cuVS不透明索引的常驻量用RMM活跃分配差分，标作估计，不能与精确张量清点混称。
