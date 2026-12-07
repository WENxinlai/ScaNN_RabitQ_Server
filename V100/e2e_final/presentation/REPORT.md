# 分区与端到端结果：统一绘图版本

本目录从已完成RESULT.json重新生成，不执行新性能实验，不改历史图。SOURCES.json记录输入hash；未知值为N/A。
旧partition_opt/e2e中的Spherical KMeans是自有受控GPU实现（最多100轮），Warm only为球面热启动20轮、refine=0，仍有最终各向异性分配。该旧图没有Faiss。
本图来自阶段2A：自有ordinary/spherical与Faiss均20轮，球面frac=1/.5；cuVS hierarchical原生100轮，E-means原生5 epochs，CG3为15轮球面+3轮精修。不同算法预算明确记录，不解释为同数学工作量微基准。
分区时间包含抽样、训练、最终全量分配、倒排整理/工作区及同步；排除IO、共同归一化、初始H2D、JIT与量化。Faiss内部CPU更新和搬运计入。该口径不能标Clustering Only。
PARTITION_PEAK_MEMORY是构建活跃峰值，含输入；不是最终分区存储。Faiss原生分配未被Torch覆盖，N/A。GPU进程采样峰值已补测完成，见 ../partition_memory_diagnostic/REPORT.md，不与活跃峰值混合。
INDEX_MEMORY是完整查询索引常驻量，CAGRA补计所需原始FP32向量；其他不透明cuVS采用分配器估计。精确口径见INDEX_SUMMARY.csv。
SIFT的Ours/E-means查询走FP16回退，Ours与同分区FP16共用测量。未完成/不支持项见STATUS.csv，不填0。
Okabe-Ito只有8个基础颜色。全局固定颜色与marker/hatch/linestyle组合；超过8方法时使用不同形状/纹理区分，不能保证无限种唯一颜色。

|数据集|方法|分区时间s（均值±SD）|活跃峰值GiB|CV|最大簇|
|---|---|---:|---:|---:|---:|
|GIST|cuVS Balanced / Hierarchical|10.784 ± 0.205|3.747636329382658|0.332|1279|
|GIST|ScaNN CG3 (15 warm + 3 refine)|7.156 ± 0.058|3.8432488441467285|0.454|1554|
|GIST|E-means (GPU)|3.461 ± 1.282|4.277446746826172|0.570|1970|
|GIST|Faiss GPU Spherical (frac=0.5)|12.161 ± 0.169|N/A|0.502|1887|
|GIST|Faiss GPU Spherical (frac=1)|22.184 ± 0.143|N/A|0.466|1560|
|GIST|Ordinary K-Means (GPU)|6.965 ± 0.005|3.703643798828125|0.448|1543|
|GIST|Spherical K-Means (Ours, frac=0.5)|3.652 ± 0.002|5.455726623535156|0.486|1685|
|GIST|Spherical K-Means (Ours, frac=1)|6.997 ± 0.073|3.6724777221679688|0.451|1521|
|LAION|cuVS Balanced / Hierarchical|6.149 ± 0.115|1.9647901058197021|0.269|1284|
|LAION|ScaNN CG3 (15 warm + 3 refine)|4.131 ± 0.151|2.068288803100586|0.367|1496|
|LAION|E-means (GPU)|1.538 ± 0.004|2.3984198570251465|0.355|1164|
|LAION|Faiss GPU Spherical (frac=0.5)|7.440 ± 0.181|N/A|0.412|1403|
|LAION|Faiss GPU Spherical (frac=1)|13.175 ± 0.396|N/A|0.381|1404|
|LAION|Ordinary K-Means (GPU)|4.107 ± 0.093|2.0109729766845703|0.353|1489|
|LAION|Spherical K-Means (Ours, frac=0.5)|2.105 ± 0.004|2.91829252243042|0.408|1463|
|LAION|Spherical K-Means (Ours, frac=1)|4.013 ± 0.003|1.9789743423461914|0.372|1501|
|SIFT|cuVS Balanced / Hierarchical|2.236 ± 0.174|0.5153989782556891|0.232|1624|
|SIFT|ScaNN CG3 (15 warm + 3 refine)|1.321 ± 0.141|0.6139307022094727|0.333|1993|
|SIFT|E-means (GPU)|0.568 ± 0.006|0.8258004188537598|0.329|1863|
|SIFT|Faiss GPU Spherical (frac=0.5)|2.647 ± 0.025|N/A|0.343|2261|
|SIFT|Faiss GPU Spherical (frac=1)|4.354 ± 0.079|N/A|0.325|1917|
|SIFT|Ordinary K-Means (GPU)|1.418 ± 0.135|0.5943384170532227|0.319|1957|
|SIFT|Spherical K-Means (Ours, frac=0.5)|0.763 ± 0.093|0.7957777976989746|0.354|2223|
|SIFT|Spherical K-Means (Ours, frac=1)|1.238 ± 0.018|0.5631723403930664|0.333|1967|
|COHERE|cuVS Balanced / Hierarchical|8.376 ± 0.252|2.9990775361657143|0.335|1399|
|COHERE|ScaNN CG3 (15 warm + 3 refine)|5.728 ± 0.021|3.09096622467041|0.539|1808|
|COHERE|E-means (GPU)|2.209 ± 0.004|3.475532054901123|0.553|2161|
|COHERE|Faiss GPU Spherical (frac=0.5)|10.039 ± 0.106|N/A|0.564|1764|
|COHERE|Faiss GPU Spherical (frac=1)|18.486 ± 0.252|N/A|0.547|1622|
|COHERE|Ordinary K-Means (GPU)|5.670 ± 0.011|2.9860095977783203|0.537|1720|
|COHERE|Spherical K-Means (Ours, frac=0.5)|3.017 ± 0.092|4.3801703453063965|0.588|1974|
|COHERE|Spherical K-Means (Ours, frac=1)|5.664 ± 0.035|2.954843521118164|0.538|1805|
|OPENAI|cuVS Balanced / Hierarchical|16.351 ± 0.380|5.978071875870228|0.275|1274|
|OPENAI|ScaNN CG3 (15 warm + 3 refine)|11.211 ± 0.102|6.10509729385376|0.365|1408|
|OPENAI|E-means (GPU)|4.230 ± 0.036|6.810135364532471|0.393|1303|
|OPENAI|Faiss GPU Spherical (frac=0.5)|18.043 ± 0.141|N/A|0.380|1253|
|OPENAI|Faiss GPU Spherical (frac=1)|33.747 ± 0.103|N/A|0.372|1327|
|OPENAI|Ordinary K-Means (GPU)|10.931 ± 0.053|5.860777854919434|0.364|1391|
|OPENAI|Spherical K-Means (Ours, frac=0.5)|5.735 ± 0.013|8.683846950531006|0.387|1309|
|OPENAI|Spherical K-Means (Ours, frac=1)|11.018 ± 0.073|5.844353675842285|0.365|1397|
