# LAION/SIFT 索引存储与构建、查询峰值扩展

2026-10-27用户要求补LAION/SIFT，并在范围确认中明确增加构建/查询峰值；沿用T2I每方法3次fresh-build的独立进程测法。首轮提议的“只清点一次存储”已被用户补充覆盖。

- LAION/SIFT各1M，单张空闲V100，不同数据集、方法、重复均独立进程串行。T2I复用20261023成功结果，不重测。
- Ours固定P0，K2000/T.1/seed100/100轮/tol1e-5、8-bit/128量化候选，cuda_cached/fused。索引七张量必须匹配P0。
- 独立query前1000/10000、cosine精确GT、k10、Recall≥.95；Ours SIFT top_c40/32，backend v9q32t64/v8q64prefetch；LAION176/180，v7q32prefetch。均histogram，静态context SIFT两batch及LAION小batch开启，LAION大batch关闭。
- CAGRA FP32、图32/64、NNDescent20；历史达标最快搜索(itopk,iterations,width)：SIFT(64,56,1)/(128,48,1)，LAION(256,88,2)/(256,80,2)。固定参数不扩扫描，重复搜索自然非确定性逐次保存。
- 一份部署索引支持两个batch，因此Ours常驻存储计入该数据集使用的静态context（三个新增数组4024004字节），同时单列不含context的核心索引量。context持有的原assignments/ids引用按底层storage去重，不重复计算。LAION大batch调用不使用context，仍保留该部署对象供小batch使用。
- 每方法3次完整重新构建，峰值包含GPU原始输入、预计算、工作区、聚类/建图、量化、重排和context准备；统计边界外为IO/归一化/H2D/JIT，上传后的输入空间仍计入。没有缓存零成本构建。
- 释放Ours多余base后检验ID/分数完全一致；CAGRA输入若被索引借用保留owner。常驻状态不留query/GT/结果。每batch上传本批query，预热2次，再做3次峰值记录；完整query所有动态分配和输出计入，查询结果存活时读取峰值。
- 计数采用原Torch/RMM实现，活跃量与预留量分列；分配器覆盖不到的CUDA/库内存不作精确物理峰值声明。GPU进程监控只作采样下界和干扰审计。本次不新增正式QPS或建索引时间测量。
- 索引存储使用唯一数组storage（Ours）和实际数组shape/dtype（CAGRA），不包含临时工作区/闲置预留；新图按原始向量、编码、辅助信息和图结构堆叠。质量未达门槛的运行必须标注，不补造结果或自行加预算。

产物目录`V100/similarity_join_analysis/20261027_memory_extension/`；新建三数据集索引存储图及运行时峰值图，保留全部旧图。原始JSON、GPU监控、配置、源码指纹和汇总CSV一并归档。
