# 解耦两阶段 v2 定向补测

## 状态与口径

{'SIFT': 'complete', 'T2I_OOD': 'complete', 'LAION_OOD': 'complete', 'LAION_ID': 'complete', 'GIST_ID': 'complete', 'DEEP_ID': 'complete'}

本轮全部为离线质量验证。D/D′是Stage1维度减少比；存储比为打包编码及必要元数据模型，均不是实测QPS或GPU峰值。delta为同一候选簇集合的原向量FP16基线Recall减去最终Recall，以下以百分点报告。

SIFT/T2I均10K测试query，LAION OOD为10K文本query，LAION ID为448独立图像query；GIST使用原数据1000条query，Deep使用10K query。各base1M；都扫描top_c32/48/64。GIST/Deep使用新建普通KMeans分区，其他复用既有分区，跨数据集差异包含分区影响。

## A. SIFT：固定D′64、R128，只替换尾码精度

|top_c|FP16基线|4-bit最终|8-bit最终|8-bit delta（百分点）|≤0.2pp|
|---:|---:|---:|---:|---:|---|
|32|95.572%|94.198%|95.935%|-0.363|通过|
|48|97.445%|95.858%|97.845%|-0.400|通过|
|64|98.276%|96.566%|98.688%|-0.412|通过|

8-bit使用每32维FP16 scale及signed[-127,127]，4-bit使用[-7,7]。4-bit/top_c32应复现94.198%。同一粗排Top-R被两种尾码复用，故此差异直接对应精排表示。8-bit高于原向量FP16基线是当前不同浮点表示下的排序结果：旋转残差表示与直接对原向量取FP16并不逐位等价，不代表超过精确FP32。

## B. 同模态：满足delta≤0.2pp的最快理论维度配置

同一top_c内按最大D/D′、较小R、较高Recall选取。没有达标项则列该top_c最小delta；完整两种投影全部点在ALL_POINTS.csv。

|数据集 / query数|top_c|投影|D′|R|D/D′|FP16基线|Stage1覆盖|最终Recall|delta(pp)|索引压缩比|≤0.2pp|
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|GIST_ID / 1000|32|residual_moment_v1|160|64|6.00|82.920%|82.860%|82.820%|+0.100|1.63|通过|
|GIST_ID / 1000|48|residual_moment_v1|160|64|6.00|88.710%|88.670%|88.610%|+0.100|1.63|通过|
|GIST_ID / 1000|64|residual_moment_v1|160|64|6.00|91.910%|91.880%|91.810%|+0.100|1.63|通过|
|DEEP_ID / 10000|32|original_moment_v1|48|128|2.00|95.247%|89.221%|89.011%|+6.236|1.17|未通过|
|DEEP_ID / 10000|48|original_moment_v1|48|128|2.00|97.143%|90.673%|90.448%|+6.695|1.17|未通过|
|DEEP_ID / 10000|64|original_moment_v1|48|128|2.00|98.109%|91.394%|91.155%|+6.954|1.17|未通过|
|LAION_ID / 448|32|residual_moment_v1|256|128|2.00|95.491%|95.491%|95.357%|+0.134|1.30|通过|
|LAION_ID / 448|48|residual_moment_v1|256|128|2.00|96.942%|96.964%|96.808%|+0.134|1.30|通过|
|LAION_ID / 448|64|residual_moment_v1|256|128|2.00|97.656%|97.723%|97.567%|+0.089|1.30|通过|

LAION图像只有1,000,448行：前1M是base，末448是query，无行ID重叠。448条query时，1个GT命中对应0.02232个百分点；样本量较小。本轮未用跨模态文本query替代图像query。Deep为96维额外ID对照，不是高维数据；ANN-Benchmarks deep-image原库为9,990,000行，本轮取train前1M、沿用独立test。

## C. OOD：Query-Aware 是否提高粗排覆盖

以下固定最大D′（T2I80、LAION160）/R128，每个top_c报告本轮beta网格最佳；这是诊断性的测试集网格汇报，非独立验证集选定后盲测。提升相对v1纯底库残差二阶矩；另列中心化残差Cov以隔离中心化影响。

|数据集|top_c|v1残差PCA|中心化残差Cov|最佳beta|Query-Aware覆盖|提升(pp)|
|---|---:|---:|---:|---:|---:|---:|
|T2I_OOD|32|62.789%|62.891%|0.50|74.683%|+11.894|
|T2I_OOD|48|63.312%|63.382%|0.50|75.590%|+12.278|
|T2I_OOD|64|63.573%|63.625%|0.50|76.067%|+12.494|
|LAION_OOD|32|72.423%|72.380%|0.75|73.459%|+1.036|
|LAION_OOD|48|75.385%|75.329%|0.75|76.545%|+1.160|
|LAION_OOD|64|76.974%|76.910%|0.75|78.171%|+1.197|

Query-Aware严格使用query第10000:20000行训练，前10K测试；源ID不重叠，并过滤归一化后舍入5位与测试相同的训练行。Cov使用中心化二阶矩、分母n，按用户公式直接混合，不做trace归一化。查询使用原始归一化Q；R为base减所属中心。均值仅用于拟合协方差，评分继续使用正交旋转后的原query与残差并加中心分数。训练范围、保留ID、hash和协方差trace均单独保存。

## 数据、验证与解释

- 原始下载、FP32规范化文件、GT与分区缓存在`.cache/stpq/decoupled_v2/`，不提交Git。来源：[ANN-Benchmarks dataset construction](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py)。GIST原始来源TexMex，Deep为deep10M派生。新GT按cosine重算，不使用下载文件内的L2/其他库规模GT。
- `DECOUPLED_V2_PROTOCOL.md`、每任务MANIFEST/PROGRESS/PCA、TRAIN_TEST_SPLIT/COVARIANCE（OOD）、GT_AUDIT/PREPARE（新增ID）及完整CSV可追溯。新数据分区耗时只记录准备过程，不作为正式构建性能比较。
- FP32/FP16运算与GPU Tensor Core部署不等同；本轮只能判断候选质量、8-bit表示误差和压缩空间，尚未验证Top-R整理/精排的实际时间。
- 当前没有修改原生产分区、量化、查询文件，没有实现STPQ CUDA。
