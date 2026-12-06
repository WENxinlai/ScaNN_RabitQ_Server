# 最终实验阶段2：本地三数据集（已确认，后台执行）

本协议于2026-12-06获用户确认，并追加Faiss GPU安装与两档训练比例。已后台提交，按2A→2B执行。新增编排/适配器放baseline/stpq/final_e2e/，结果放V100/e2e_final/stage2_local/。根目录生产文件保持不变；现有下载目录、文件和下载进程不修改。Cohere/OpenAI仅预留数据注册接口，本次不自动追加其正式测量。

## 1. 环境及预检

|用途|环境|实测版本/来源|
|---|---|---|
|Ours、FP16、CG3、E-means|/home/lwx/.conda/envs/TCR|Python3.10.20，PyTorch2.6.0+cu124|
|cuVS分区、IVF-Flat/PQ、CAGRA|/home/lwx/.conda/envs/cuvs_env|Python3.10.20，cuVS/pylibraft/RMM26.2.0，CuPy14.0.1|
|cuVS IVF-RaBitQ C++|/home/lwx/.conda/envs/cuvs_bench_env|源码VERSION26.06.00，HEAD52793fc83b61d52e44922b45d0e7a764ca24c657，有既有本地修改；cpp/build/libivf_rabitq.a存在|
|E-means|baseline/emeans_avq/partition.py|加载本地官方tensor native实现，外部仓库HEAD07240b2437523629102dc766a97e3f5611d2124a；运行前另锁实际源码hash|
|Faiss GPU|既有TCR环境|faiss-gpu-cu12 1.14.1.post1；模块1.14.1，8张GPU可见，正式进程只暴露1张|

cuVS模块导入需要LD_LIBRARY_PATH优先指向cuvs_env/lib；未设置时系统libstdc++缺CXXABI_1.3.15。已验证设置后相关模块可导入；尚未将导入成功视为所有新维度的GPU正确性通过。RaBitQ保存源码diff指纹、静态库/新适配器hash，不称未修改的上游发行版。cuVS公共KMeans接口未暴露seed；如内部固定seed无法设置，记录原生行为，不声称所有库共享初始中心。

## 2. 数据、运行与正确性

- SIFT1M×128，独立query前1000/10000；LAION前990448条image base、末10000独立image query，前1000/10000；GIST1M×960、独立1000query。
- 统一归一化FP32，复用并核验现有cosine精确GT k10、输入hash、LAION划分。训练/PCA仅base。GIST10条零向量保留逻辑ID，内积得分为0。
- 单张空闲32GiB V100、数据集/方法独立进程串行，CPU线程8。固定GPU，记录UUID及外部占用；若被抢占暂停/标记受干扰结果并整组复测，不选最快轮。不在阶段1正在评估的GPU并发；下载照常运行。
- 小规模先检查标签/ID/有限分数/并列规则与GT；CUDA-STPQ与同候选PyTorch参考核对。百万阶段再核验分区及代表预算结果。所有原始参数点保留，失败/OOM/未达标明确记录。

## 3. 2A 分区网格

统一K2000、受控实现seed100；预热1次、正式3次fresh分区（24配置、72次正式构建）。同一受控初始化文件；原生库初始化差异单列。

|方法|训练设置|最终全量分配|
|---|---|---|
|普通GPU KMeans|全量，固定20轮，保留空簇旧中心|平方L2|
|球面GPU KMeans f1/f0.5|20轮，frac1/.5，保留空簇旧中心|内积|
|优化ScaNN CG3|全量球面15轮+CG3精修3轮；SIFT T=.1、LAION/GIST T=.05，reg1e-8，固定轮数|对应各向异性损失|
|cuVS balanced/hierarchical|原生hierarchical，100轮，sqeuclidean|原生predict|
|E-means|native FP32、quantizer=None、seed100、5epochs|最终中心重新assign|
|Faiss GPU球面 f1/f0.5|20轮、nredo1、seed100，显式训练子集frac1/.5，max_points_per_centroid≥1000|GpuIndexFlatIP全量assign|

Faiss仅用`pip install --no-cache-dir --no-deps faiss-gpu-cu12`轻量安装，未建环境或改动其他依赖。Faiss训练内的CPU中心更新、归一化及必要CPU/GPU拷贝全部计时。Torch活跃计数器不覆盖Faiss原生分配，其总活跃峰值标为不可直接获得，GPU进程采样含上下文/池预留，单列为诊断估计，不能冒充活跃峰值。

CG3的T由已有W1探索结果预先固定，报告选择来源，不称独立盲测最佳T。普通与球面同20轮，原生100轮/5epochs记录清楚，性能差距不全归于kernel。

计时从GPU归一化FP32数据就绪开始，包括抽样、权重/工作区、训练、最终分配、倒排整理及同步；排除IO/归一化/H2D/JIT/质量审计。不包含量化/PCA/查询。报告均值、样本标准差、每次train/final_assign/organize与总时间。

每次正式分区均评估：统一FP32内积选簇，同一全维FP16扫描器（FP32累加），top_c32/48/64/96；Recall@10、候选覆盖率、平均/p95扫描量、簇大小CV/max/empty。目标扫描量取实测达标点的最小值，不插值；LAION/SIFT目标.95，GIST.90及.95。FP16是全候选无量化扫描，数值仍为FP16表示，单列其与FP32 GT的舍入差异。

显存：构建阶段活跃峰值含GPU输入，另报扣除初始常驻量的增量峰值；PyTorch计数器/RMM统一分配器统计，排除内存池预留与其他进程。2A分区峰值与2B完整构建峰值分列。

## 4. 2B 自有链路固定配置

同一逻辑数据/GT与2A一致。新分区需新建PCA与编码，旧CUDA v2只复用实现，不搬用旧QPS。

|链路|分区|查询表示与参数|
|---|---|---|
|Ours|球面f1，20轮|SIFT全维FP16；LAION head256/R128/local32；GIST head160/R64/local16|
|E-means+同一引擎|native5epochs|与Ours同维度回退规则、head/R/local；PCA在自身分区残差上重训|
|原系统ScaNN+RaBitQ|Full各向异性，T=.1、最多100轮/tol1e-5，原cached/增量路径|8bit、128候选t融合量化，采用STPQ之前已接纳查询backend；GIST用已有960D适配，记录扩展身份|
|同分区Full FP16|与Ours同一球面f1中心/标签|SIFT既有FP16；LAION512/GIST960使用双侧K-tiling64|

“原查询”按已接纳的pre-STPQ优化查询定义，不换回早期未优化reference；SIFT小batch v9、大batch v8，LAION v6 q32 alias、GIST已有960D适配。冻结实际调用和context/routing配置。

STPQ固定100K base-only残差未中心化二阶矩PCA、seed100；FP16 head与query、FP32累加、group32 signed8bit tail与FP16 scale，使用CUDA v2融合归并精排。高维显式选择该分支，不执行已取消的W4能量阈值校准；SIFT不建立无用的STPQ索引。不同分区固定相同head/R/local，不按测试集调新参数；未达标如实报告。

自有链路top_c统一13档：4/8/16/24/32/48/64/96/128/256/512/1024/2000。每条曲线固定一个索引/布局配置；Ours与同分区FP16使用同一份已保存分区。SIFT这两条路径完全相同，表格标注共享结果，不伪造独立性能差异。

## 5. 2B 外部基线

外部IVF固定n_lists2000；query从GPU FP32输入到GPU结果，所有内部转换/旋转/路由/搜索计时，不额外加原始向量精排。

|方法|构建固定参数|搜索网格|
|---|---|---|
|cuVS IVF-Flat|inner_product，20轮，全量训练，add_data_on_build=True，adaptive_centers=False|n_probes同上述13档|
|cuVS IVF-PQ|inner_product，20轮，50%训练，pq_bits8，pq_dim=D(128/512/960)，subspace，force_random_rotation=False，add_data=True|n_probes13档；LUT FP32/FP16两条固定配置，internal/coarse均FP32，max_internal_batch4096|
|cuVS IVF-RaBitQ|8bit/dim，20轮，每簇最多256训练样本，fast_quantize=true/false分别建索引，原生L2|LUT16，n_probes13档，两个索引结果分开保存/画线|
|CAGRA|FP32，inner_product，degree32/intermediate64，NN-Descent20轮，无压缩|itopk32/64/128/256/512/1024 × max_iterations16/32/64/128/auto × width1/2/4，共90点；algo/team/block保持auto|

PQ此配置每原始维约8bit，不把8bit码字索引误称PQ天然每维8bit。Flat20轮为本轮新协议，与历史300轮构建时间不能混用。固定图配置不声称CAGRA全局最优；所有方法按本轮实测网格达到目标Recall的最快聚合点比较，并保留完整曲线。

L2 RaBitQ与cosine排序仅在非零单位向量上等价。GIST原10条零向量单独保留ID、得分0；原生RaBitQ索引仅存999990非零向量，查询计时内映射ID并将零向量候选合并最终top10。零query统一处理；统计逻辑总库1M与物理非零数量并检查与完整cosine GT一致。记录额外ID映射/合并存储和时间，不悄悄删除输入数据。其他方法用完整原输入及IP。若L2/内积接口或维度不支持，停止该项并报告，不偷偷更改指标/维度/精度。

## 6. 构建、查询、存储与汇总

- 2B每条独立链路预热1次、fresh完整构建3次，完整计入分区/PCA/量化/重排/静态查询准备/同步，排除IO、归一化、H2D、JIT。记录3次完整总时间与分项；不可把各阶段最小值相加。2A独立分区耗时不能直接冒充2B实测总构建。
- 固定第一份正式构建索引作完整曲线，其他两份核验规模/有效性与代表预算Recall，不挑质量最好者。Ours/FP16共同分区来自同一正式trial；必要时复用分区仅用于质量配对，缓存加载不计零成本fresh构建。
- 查询每点正序与反序各预热2次+3×3同步wall-clock。包含GPU FP32 query预处理、选簇、动态分配、routing、扫描、local/global选择及精排，到GPUtop10；排除IO/初始传输/D2H/GT/JIT/build。取两轮全部计时平均延迟后QPS=batch/平均秒，不平均倒数，不取最快值。
- 目标LAION/SIFT .95，GIST .90；报告实际Recall及参数。无达标点标unreached；搜索网格不足先报告，扩网格需再确认。选点为固定网格中的吞吐比较，不声明测试集外泛化最优。
- 常驻量按实际查询必需GPUbuffer去重统计，包含必要原向量、编码、PCA、图、中心、offset、ID及static context，排除query、临时、池预留。原生库先审计访问器；若无法精确清点，明确标为allocator差分估计或不可获得，不能用模型值冒充实际字节。
- 独立阶段诊断在top_c64及各方法目标点进行；自有链路拆预处理/选簇/routing/Stage1/融合后处理；原生库没有内部阶段API时报告公开阶段，不将黑盒总耗时伪拆解。
- PNG纵轴对数10的幂、每面板横轴刻度，recall@10/QPS；主图x范围.85–1.0，图例Ours。全原始点CSV保留，展示固定配置的非支配实测曲线，无外推/填补。内存、build和阶段PNG另列。
- 结果stage2_local/{partition,query,build,diagnostics}/，REPORT.md总表；代码/输入/库hash、参数、GPU监测、错误与OOM保留。保存可恢复检查点；大索引和数据不进Git。依数据注册增量追加Cohere/OpenAI需阶段1确认配置后再授权。

## 7. 当前状态

Faiss安装与小规模GPU接口检查通过。2A已在GPU6后台独立session串行执行；2B在独立正确性检查通过并写入QUERY_READY.json后自动接续，2A结果单独生成报告。与新数据下载并行，不占用其数据目录、不删除缓存。

## 原生RaBitQ接入审计

本地GPU build产生逐向量short-code布局，而LUT16消费逐簇转置布局；官方deserialize的`IVFGPU::load_transposed`包含这一转换。本适配器在构建末尾以GPU kernel执行相同转置（计入完整准备时间），不改原生库源码、不改变量化/搜索算法。初次仅检查有效ID未发现错误，随后全探针精确GT检查发现并修复；失败记录保留在setup/attempts/rabitq_untransposed，正式评测需先通过Recall正确性门槛。
