# Decoupled v2：定向离线验证

用户2026-12-04授权本轮，只使用离线PyTorch；不实现CUDA、不改生产代码，不报告QPS。
入口 `decoupled_v2.py`，复用v1的扫描、稳定score/ID排序与候选合并；输出 `V100/stpq/decoupled_v2/`。

## 固定口径

- 归一化FP32输入，cosine全库精确GT，k10；相同FP32内积选簇，top_c32/48/64。
- SIFT/T2I/LAION沿用v1已缓存的2000簇中心/标签；LAION是已有CPU ScaNN AVQ分区。
- v1的“PCA”为100K base、seed100的未中心化二阶矩特征向量，投影不减均值；保留此路径用于重现。
- query与head为FP16，FP32乘加（TF32关闭）。完整原向量FP16同候选基线；delta=基线Recall−最终Recall，0.002即0.2个百分点。
- group_size32，signed对称4bit [-7,7] / 8bit [-127,127]，FP16 scale，末组补零；scale下溢使用最小正FP16。先舍入scale再编码。存储按打包模型算，不使用离线临时FP32/解码副本的大小。
- 每簇保留128个粗排候选，再全局Top-R；R≤128，局部截断不损失粗排的全局Top-R。此次不混入local16/32变体。

## 三组补测

1. SIFT1M / 10K query：残差二阶矩PCA，D'=64，R128，4bit/8bit，三个top_c；先验证能重现v1的94.198%。
2. 同模态：LAION固定image前1M为base，末448行为独立query（用户另行确认）；GIST/Deep用户授权下载。两投影（残差/原向量二阶矩），D'=floor(D/{2,3,4,6})，tail8bit，R64/128。使用本地全部独立query，上限10K，实际数量如实报告。Deep为96D额外ID对照。
3. OOD：T2I/LAION原独立test query前10K不变；原始query文件第10000:20000行训练。过滤与test归一化后舍入5位相同的行，保存训练ID列表与hash。训练query不参与GT、测试query不参与协方差拟合。使用中心化协方差（分母n），Q为归一化原query，R为base残差；不归一化各协方差trace。K_beta=(1-beta)Cov(Q)+beta Cov(R)，beta0/.25/.5/.75。额外比较纯残差Cov（beta1）与v1纯残差二阶矩，隔离中心化的影响。T2I D'=32/48/64/80，LAION64/96/128/160，R128；本组只评估Stage1覆盖，不测尾码。

## 新数据准备（用户另行确认）

公开来源 ANN-Benchmarks（https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py），下载原始HDF5保存在`.cache/stpq/decoupled_v2/downloads/`，不上传。
GIST使用train前1M和test；Deep使用deep-image-96-angular的train前1M和test，保留来源split信息，区别于其他Deep1M拆分。原文件L2/angular GT均不用，重新计算归一化cosine GT。
无已有分区：`prepare_decoupled_id.py`普通GPU PyTorch KMeans，seed100、base-only100K训练、K2000、固定20轮、空簇保持、最终全量重新分配。训练固定一次，所有配置复用，不能将分区差异误归因于数据分布。
GT为FP32、TF32关闭，全库分块精确Top10，另8条query FP64检查。并行作业仅用于加速离线分析，运行时长不作为性能比较。

## 验证与解释边界

4bit与v1逐元素一致；4/8bit标量参考（含零/短尾组）、协方差NumPy参考、稳定Top-R和精排复用v1测试。记录源码hash和生产文件hash。报告Stage1覆盖、最终Recall、delta、D/D'和模型存储比；维度减少不等于实际加速。SIFT门槛0.2个百分点；ID另列0.2/0.3个百分点。OOD以相同D'/top_c比较覆盖提升，不跨配置挑选后宣称普遍收益。
