# 阶段2修复后恢复与文本扩展（2026-12-07，已确认）

## 已完成修复与门槛

- fused_merge_rerank：动态tc共享内存16tc字节；另有固定R工作区2048字节。tc128总4096字节，与旧版相同；tc1024总18432字节。跨步初始化，最大1024；tail/scales乘法改size_t，未融合参考同样加固。
- 单元验证：512/768/960/1536维 × tc32/64/128/256/512/1024 × (local16,R64)/(local32,R128)，共48组；每组含完整候选、并列、填充及不足R候选，debug开/关都检查。归并候选ID/分数及精排最终ID/分数与未融合参考逐位一致；tc1025正确拒绝。
- Stage1 head192/256与Full FP16 768/1536通过真实routing+扫描对密集FP32累加参考检查。Full FP16沿用64D双侧tiling，放宽原1024D入口限制到1536，不修改根生产代码。
- ptxas sm70：fused40寄存器，2048字节静态smem，spill load/store为0；Full FP16 80寄存器、无spill。容量修复尚未作正式QPS无回退结论。
- CAGRA26.2公开dataset/graph视图验证输入别名；DeviceTensorView原始DLPack strides为元素单位，清点时显式换算字节。新运行清点两个查询必需buffer并按指针去重，RMM差分单列。旧百万记录补加N×D×4的外部原向量，明确为重建统计，保留原始RESULT与旧报告，不重写QPS。

证据：stage2_local/setup/MERGE_CAPACITY_CORRECTNESS.json、CAGRA_MEMORY_AUDIT.json、CAGRA_MEMORY_CORRECTION.json。

## 步骤2：恢复四条STPQ链路

- LAION990448 image base/独立10K image query：Ours、E-means，各batch1000/10000，head256/R128/local32。
- GIST1M/独立1K query：Ours、E-means，batch1000，head160/R64/local16（沿用stage2_local冻结参数）。
- 四条构建链路，共六条batch曲线。保留先前失败日志及单向partial点，使用新attempt目录完整重跑；不拼接不同索引点。不重跑已完成的其他方法或2A。
- 每链路预热一次完整build＋三次fresh正式build，第一份索引正反序查询，后两份正确性复核。原有球面/E-means分区、PCA/8-bit group32尾码参数不变。

## 步骤3：两文本数据集2A+2B

- Cohere768、OpenAI1536：复用阶段1已锁定1M base/10K独立test（前1000/10000），保持validation/test隔离及cosine精确GT/k10。训练/PCA仅base，不再用test挑head/R/local。
- Cohere192/128/local32；OpenAI256/64/local32；两种分区接入相同冻结查询引擎。Full FP16统一64D K-tiling。
- 2A每数据集8项：普通全量KMeans20轮，球面f1/f.5各20轮，Faiss球面f1/f.5各20轮（显式子采样/max_points_per_centroid≥1000），cuVS balanced100轮，E-means native5epochs，球面15轮+CG3精修3轮（全量，T=.05，reg1e-8）。CG3 T=.05沿用本地高维参数，两个文本未扫T，不标“文本最优T”。seed100/K2000；原生初始化差异记录。
- 2A预热1＋正式3次；含抽样、训练、workspace、最终全量分配、倒排整理与同步；排除IO/归一化/H2D/JIT。统一FP16质量top_c32/48/64/96；报告Recall、覆盖率、实际扫描量、均衡、构建活跃峰值。Faiss原生内存不能由Torch计数器完整覆盖，单列采样和缺失项。
- 2B每数据集9条索引链路：Ours、E-means+STPQ、Full ScaNN+融合8bit RaBitQ+pre-STPQ已接纳扫描、同球面分区Full FP16、cuVS Flat/PQ、cuVS RaBitQ fast/individual、CAGRA。完整build预热1＋正式3，包含分区/PCA/量化/重排/静态准备，不将加载缓存当fresh build。
- 原系统Full ScaNN T=.1/100轮上限/tol1e-5；外部Flat20轮全量、PQ20轮50%训练/pq_bits8/pq_dim=D/subspace，无额外精排；RaBitQ每维8bit/20轮/每簇最多256训练样本，fast两种分别建库；CAGRA图度32/中间64/NN-Descent20轮/FP32内积。
- 查询从GPU FP32 query到GPU Top10，包含所有预处理、临时分配、routing、评分、选择与精排，排除IO/初始传输/回传/GT/JIT/build；每点正反序各2warm+3×3同步wall-clock，平均全部延迟再计算QPS。文本目标Recall≥.95；阶段诊断与正式计时分开。
- cuVS IVF探针与自有top_c同网格；PQ LUT FP32/FP16固定配置分别记录；CAGRA itopk32/64/128/256/512/1024 × max_iterations16/32/64/128/auto × width1/2/4，共90点。
- 环境沿用TCR Torch2.6.0+cu124/Faiss1.14.1（distribution1.14.1.post1）、cuvs_env26.2.0、既有本地修改cuVS RaBitQ26.06静态库、E-means既有native源码。新维度各库先通过小规模正确性；OOM或维度不支持记失败，不暗改数据、精度或算法。
- 单张空闲V100，方法/数据集独立进程串行，CPU8核；后台独立session并监测占用、检查磁盘。下载/原数据不变，输出stage2_text；最终五数据集总汇保持各结果来源可追溯。PNG、recall@10/QPS/Ours，保留旧图。

## 已确认的搜索容量边界

原stage2_local是13档top_c：4/8/16/24/32/48/64/96/128/256/512/1024/2000。
本次fused按用户要求最大1024，因此2000必须明确处理：

- 用户已确认保留13档，tc≤1024用新fused，tc2000用已有未融合全局Top-R+Stage2等价参考，全部动态分配和中间读写计时并标backend；通过回退正确性门槛后运行。
- 不改变原始系统查询实现：原pre-STPQ full-D RaBitQ扫描上限1024D；1536D q32需144KiB共享内存，超过V100单block限制。OpenAI原系统若无法支持则明确记录失败，不擅自改变tile或算法。
