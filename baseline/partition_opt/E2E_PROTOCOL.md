# A1/A3/A4 正式端到端分区协议（2026-12-05）

用户确认原任务及补充问题；GPU6 V100 32GB，独立进程串行。
代码只在 baseline/partition_opt/ 修改；结果 V100/partition_opt/e2e/，大缓存 .cache/partition_opt/e2e/ 不提交。

## 数据、训练与网格

SIFT 1M×128＋独立10K query；LAION前990448 image base＋末10K独立image query；GIST 1M×960＋1K query。复用STPQ v2读取与精确cosine GT，统一归一化FP32，K2000。
A3四组(warm,refine)=(20,0)/(15,3)/(15,5)/(20,5)，交叉A4 frac=.25/.5/1，共12个CG3配置/数据集。
以seed100 CPU随机排列生成嵌套训练子集，公共非零初始样本；初始化、抽样和工作区全部计时。
热启动球面分配为FP32内积argmax；每次更新向量和后归一化；两阶段各自检查相对位移<1e-3或换簇率<.005，最多指定轮数，阶段切换重置换簇率。
精修使用原各向异性分配公式、CG3、T=.1、reg1e-8；末尾对全部base执行一次各向异性分配，包括refine=0配置。空簇保留旧中心。

A1同期对照：受控普通/球面GPU KMeans（全量、seed100、100轮上限、中心绝对位移tol1e-5）；Full GPU-ScaNN为原CachedBuilder/IncrementalBuilder、分组Cholesky64、完整损失缓存、每20轮或迁移>1/8完整刷新，100轮/tol1e-5；原生cuVS hierarchical/balanced100轮，E-means native FP32/5epochs。原生库初始化与停止策略单列，不声称共享初始化。
最后从12个CG3配置中选在两个batch/四档top_c均相对Full下降≤.0015的最快配置，配同参数CG5；若无达标者，选最大Recall下降最小的配置作诊断，不标作达标Ours。此为本网格探索性选择，不作独立测试集盲测声明。

## 零向量

GIST保留10个零向量：分配中平行项定义为0，损失为中心范数平方；safe_eta用有限默认值避免0×NaN。各向异性中心更新保持旧norm-power权重规则，零向量统计贡献为0。普通/球面/native基线保留其本身规则。初始中心排除零方向，各方法数据总数/GT保持不变。

## 耗时、显存与质量

每配置一次完整预热＋三次fresh分区；从GPU归一化FP32 base到中心、最终全量标签、倒排顺序与offsets就绪。包含抽样/初始化/预计算/动态和持久工作区/全部迭代/终止检查/最后全量分配/排序与同步；排除IO/共同归一化/H2D/导入/JIT/质量审计/FP16扫描布局。分别记录train_time、final_assign_time、organize_time；受控路径另存CUDA event分配/更新时间（总时间使用同步wallclock）。不包含RaBitQ或查询时间。
PyTorch方法记录max_memory_allocated、输入常驻、增量峰值和reserved。cuVS在独立cuvs_env进程用RMM StatisticsResourceAdaptor、CuPy也接RMM allocator，统计活跃字节；库CUDA上下文等不属于有效数据，两种allocator口径明确标注。
每次构建保存时间、轨迹和峰值；第三次输出分区保存/评估，未按三次最快者选取。普通和CG的原子归约可能有浮点变化。
所有分区共用无量化全维FP16输入、FP32累加的K-tiling扫描器（baseline/stpq/cuda_v2.full_search）；统一FP32内积选簇，top_c32/48/64/96，SIFT/LAION前1000/10000query，GIST1000。不测新QPS。
分别给实际FP16 Recall与FP32精确GT候选覆盖率（两者不是严格等价）；每query扫描量均值/p95，簇大小CV/max/empty。达标扫描量取实测达到阈值的最小扫描量；未达到记空，不插值/外推。GIST报.90/.95，其他.95。
最终按固定2048个base样本FP64独立重算分配、检查有限值/标签范围；目标值审计在计时外。共同query扫描小规模用独立FP16内积核对。

## 验收

按规格3.2分列：各预算Recall下降≤.15pp、优于普通/cuVS、CV/最大簇/空簇不恶化、SIFT<3s、LAION≥3×、GIST≥5×并快于普通/cuVS。所有加速均以本轮同期纯分区基线计算。
A2/A5单轮显存目标保留其原对照；端到端新增常驻/工作区可能不同，不把单轮显存差直接搬到本轮。历史含量化的9.554/24.180s不用于本轮加速比。
