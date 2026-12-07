# 阶段2：进度与结果

按 FINAL_STAGE2_PROTOCOL.md 执行；尚无 RESULT 的配置不代表已完成。

## 2A 分区

|数据集|方法|分区时间 mean ± sd (s)|正式次数|
|---|---|---:|---:|
|GIST|balanced|10.7841 ± 0.2050|3|
|GIST|cg3|7.1563 ± 0.0580|3|
|GIST|emeans|3.4614 ± 1.2821|3|
|GIST|faiss_f05|12.1606 ± 0.1692|3|
|GIST|faiss_f1|22.1837 ± 0.1433|3|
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
|GIST|cagra|1000|0.9|0.95655|28011|
|GIST|emeans|1000|0.9|0.91970|332572|
|GIST|flat|1000|0.9|0.93350|2747|
|GIST|fp16|1000|0.9|0.90900|101463|
|GIST|original|1000|0.9|0.92910|28241|
|GIST|ours|1000|0.9|0.90560|395381|
|GIST|pq|1000|0.9|0.90020|2508|
|GIST|rabitq_fast|1000|0.9|0.94925|31587|
|GIST|rabitq_individual|1000|0.9|0.91520|40484|
|LAION|cagra|1000|0.95|0.95250|230233|
|LAION|cagra|10000|0.95|0.96904|273441|
|LAION|emeans|1000|0.95|0.95510|288410|
|LAION|emeans|10000|0.95|0.95602|504261|
|LAION|flat|1000|0.95|0.96150|9237|
|LAION|flat|10000|0.95|0.95111|14268|
|LAION|fp16|1000|0.95|0.95970|267214|
|LAION|fp16|10000|0.95|0.95983|547201|
|LAION|original|1000|0.95|0.95470|180645|
|LAION|original|10000|0.95|0.95442|389385|
|LAION|ours|1000|0.95|0.95620|360963|
|LAION|ours|10000|0.95|0.95677|772666|
|LAION|pq|1000|0.95|0.95200|6916|
|LAION|pq|10000|0.95|0.95389|8258|
|LAION|rabitq_fast|1000|0.95|0.97220|60702|
|LAION|rabitq_fast|10000|0.95|0.95807|84472|
|LAION|rabitq_individual|1000|0.95|0.96380|77770|
|LAION|rabitq_individual|10000|0.95|0.97386|126543|
|SIFT|cagra|1000|0.95|0.96210|509484|
|SIFT|cagra|10000|0.95|0.96791|824089|
|SIFT|emeans|1000|0.95|0.96340|762270|
|SIFT|emeans|10000|0.95|0.96796|1532761|
|SIFT|flat|1000|0.95|0.95860|55197|
|SIFT|flat|10000|0.95|0.95889|52333|
|SIFT|original|1000|0.95|0.96440|735279|
|SIFT|original|10000|0.95|0.95170|1776081|
|SIFT|ours|1000|0.95|0.95450|974329|
|SIFT|ours|10000|0.95|0.95754|2113350|
|SIFT|pq|1000|0.95|未达标|—|
|SIFT|pq|10000|0.95|未达标|—|
|SIFT|rabitq_fast|1000|0.95|0.96815|144860|
|SIFT|rabitq_fast|10000|0.95|0.96681|236184|
|SIFT|rabitq_individual|1000|0.95|0.97235|145993|
|SIFT|rabitq_individual|10000|0.95|0.95320|292882|

## 2B 完整建库与常驻量

|数据集|方法|完整建库 mean ± sd (s)|常驻 MiB|常驻口径|
|---|---|---:|---:|---|
|GIST|cagra|35.8580 ± 0.3590|3784.18|Reconstructed: recorded RMM index delta + external FP32 dataset; alias verified in same-version small audit, original million-row pointers not recorded|
|GIST|emeans|3.1710 ± 0.1391|1130.46|实际查询必需张量字节去重|
|GIST|flat|7.5977 ± 0.5593|5027.10|RMM live allocation difference; opaque index buffer inventory unavailable|
|GIST|fp16|7.1827 ± 0.1088|1842.20|实际查询必需张量字节去重|
|GIST|original|76.4033 ± 0.1277|932.25|实际查询必需张量字节去重|
|GIST|ours|7.3385 ± 0.0226|1130.46|实际查询必需张量字节去重|
|GIST|pq|41.3867 ± 29.3101|1267.37|RMM live allocation difference; opaque index buffer inventory unavailable|
|GIST|rabitq_fast|2.0005 ± 0.1109|1014.00|device free-memory difference estimate includes native allocator effects; not exact inventory|
|GIST|rabitq_individual|2.4302 ± 0.1344|1014.00|device free-memory difference estimate includes native allocator effects; not exact inventory|
|LAION|cagra|26.7624 ± 1.2441|2055.37|Reconstructed: recorded RMM index delta + external FP32 dataset; alias verified in same-version small audit, original million-row pointers not recorded|
|LAION|emeans|1.6610 ± 0.0130|749.23|实际查询必需张量字节去重|
|LAION|flat|2.9704 ± 0.4048|2717.06|RMM live allocation difference; opaque index buffer inventory unavailable|
|LAION|fp16|4.2117 ± 0.1768|974.93|实际查询必需张量字节去重|
|LAION|original|26.6343 ± 0.0910|495.59|实际查询必需张量字节去重|
|LAION|ours|4.1645 ± 0.0240|749.23|实际查询必需张量字节去重|
|LAION|pq|6.8088 ± 0.0945|699.29|RMM live allocation difference; opaque index buffer inventory unavailable|
|LAION|rabitq_fast|1.7128 ± 0.4633|586.00|device free-memory difference estimate includes native allocator effects; not exact inventory|
|LAION|rabitq_individual|1.6427 ± 0.2334|586.00|device free-memory difference estimate includes native allocator effects; not exact inventory|
|SIFT|cagra|16.0673 ± 0.4851|610.35|Reconstructed: recorded RMM index delta + external FP32 dataset; alias verified in same-version small audit, original million-row pointers not recorded|
|SIFT|emeans|0.5714 ± 0.0043|248.94|实际查询必需张量字节去重|
|SIFT|flat|1.2858 ± 0.0306|694.78|RMM live allocation difference; opaque index buffer inventory unavailable|
|SIFT|original|11.1761 ± 0.0898|130.72|实际查询必需张量字节去重|
|SIFT|ours|1.3148 ± 0.0305|248.94|实际查询必需张量字节去重|
|SIFT|pq|1.9049 ± 0.2095|182.53|RMM live allocation difference; opaque index buffer inventory unavailable|
|SIFT|rabitq_fast|0.5540 ± 0.0859|190.00|device free-memory difference estimate includes native allocator effects; not exact inventory|
|SIFT|rabitq_individual|0.6775 ± 0.1331|190.00|device free-memory difference estimate includes native allocator effects; not exact inventory|

SIFT：Ours 与同分区 FP16 使用相同回退路径，共享一份查询结果。
Faiss：内部CPU更新与CPU/GPU搬运计时；显存峰值需结合GPU_MONITOR采样，Torch计数器不覆盖Faiss原生分配。
CAGRA常驻量已补计查询所需外部FP32原向量，旧记录按RMM差分加原向量重建，原始RESULT保留；新运行直接清点dataset/graph视图。其他cuVS不透明索引仍为RMM活跃差分估计。
