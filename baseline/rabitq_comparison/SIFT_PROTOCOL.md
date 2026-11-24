# SIFT量化构建与效果对照（2026-11-24，用户已确认）

- SIFT归一化FP32 1M×128；固定`kmeans_cache_sift.pt`的2000簇中心和1M分配。保持原生128维，无额外padding；输入及提取张量记录SHA。
- 方法：TCR PyTorch、TCR融合CUDA、cuVS逐向量fast=false、cuVS公共t fast=true；8-bit。TCR chunk1000、128个候选t、floor；cuVS原生搜索策略及旋转保留。
- 同一张空闲V100，独立进程串行，每方法3次fresh量化，8逻辑CPU核。先2049×128/K17合成数据接入，验证通过才正式测量；不增加搜索参数扫描。
- 主时间：base/中心/分配已在GPU→旋转、预处理、全部动态分配、编码、校正参数、原生量化输出布局及同步结束。排除聚类/IO/初始传输/JIT和质量审计。TCR context/histogram等额外查询缓存另行统计，不包含于量化器输出。
- 耗时均值/样本标准差/中位数、各阶段时间及NVML采样进程峰值。实际采样间隔及数量保留；NVML包含上下文与池预留，属于峰值下界。
- 质量：seed100固定10K数据库样本，配对独立query前10K。FP64参考精确内积；审计方向匹配、编码/因子有效性及内积RMSE。TCR原版与融合版抽样编码和辅助系数逐位比较；原生方法旋转/系数精度不同，不把误差差距单归因于t搜索。不开展ANN Recall/QPS测量。
- 环境复用TCR与cuvs_bench_env；复用首轮cuVS适配器二进制并验证源码/库/二进制SHA，无算法修改。
- 产物：`V100/rabitq_comparison/20261124_quantization_sift_v1/`。旧T2I记录保留；所有新展示图四方法颜色一致且相互不同，PNG only。

运行时设置`RABITQ_DATASET=SIFT`，使用TCR解释器依次执行`-m baseline.rabitq_comparison.prepare`与`-m baseline.rabitq_comparison.launch`。启动前需准备已核验的cuVS二进制。后台queue独立session；发现同卡外部进程则停止并保留记录。
