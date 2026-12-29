# P9 · 官方代码与适配审计

## 证据边界

- 仓库主版本、方法版本、各数据的 SHA256 和预期 SMQ 张量摘要均锁在 LOCK.json。每个 INPUT.json 另记实际读取的查询、原始 Top10、Top100、随机对、路由和 FP32 对照分数摘要。P8.5 BUILD_1 的 P 对应采样版 Y、分区 seed 100。P8 全量版、旧 STPQ 切分和 P8.5 的原生 N 均未进入 P9 正式数值。
- 复用 pure_quant_comparison 的 native 解码和 pure_quant_comparison_v3 的 FP32 表示误差口径。equal_bit_p06 的误差研究、P6-3A 的精度选择与 P6-3B/C/D 的融合实现提供代码和语义参照。final_evidence 只用于核对最终入口。没有复用历史耗时。
- 运行环境为 TCR、V100-SXM2-32GB、双路 Xeon Platinum 8260。CPU 固定 NUMA0 的 0–23 号物理核，首选 node 0 内存，压力下可跨节点。SAQ 采用 24 线程 BS 线程池和 AVX-512F/DQ/BW/VL，MRQ 采用 AVX2 FastScan、OpenMP 24 线程。单线程代码保持原样。主机与 GPU 各自的构建窗口不并发。GCC、绑定与库快照见环境清单、SMOKE_CPU 和 compile.sh。

## 官方方法

### [SAQ 实现](https://github.com/howarlii/SAQ/tree/2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52) · [论文](https://arxiv.org/pdf/2509.12086)

对应 python/pca.py、saqlib/index/ivf.hpp、quantization/saq_data.hpp、caq/caq_encoder.hpp 与 caq/caq_estimator.hpp。输入是行连续 FP32 和 uint32 标签，绕过 fvecs 文件读写。Faiss 全宽 PCAMatrix 训练并对原向量和中心应用相同仿射变换。按实际投影方差执行官方 DP，允许 64D 分段、各段 1–13 位及舍弃尾段，预算中包含每段两枚短因子。每段独立随机正交旋转，先旋转再减旋转中心，按 CAQ 原调整规则编码。设置与原生默认一致，包括最多 6 轮调整和 1e−8 容差。固定 C 随机数流初始状态 srand(1)。
正式全码估计使用原生 L2Sqr。每块先调用 compFastDist，再对所有行调用 compAccurateDist，逐段累加残差平方范数、查询残差平方范数及负二倍的校正内积。保留原 LUT 精度。IP 分支也存在，但 PCA 的平移会改变 IP，所以统一用平方 L2。以 IVF::estimate 的原生全表输出按 ID 验证受控访问。重构诊断按相同聚簇行序和旋转重新取官方 CAQ 中点码，乘以存储 rescale，逆旋转、加中心并逆 PCA。重算因子必须与已存一致。该方向向量与距离中的残差范数修正分列。
索引不需要 FP32 原向量。统计每簇 32 行短码块、两短因子、含 stride 的长码、每段 ExFactor、ID、64 字节分配补齐、原始和旋转中心、各段旋转、方差及部署 PCA 变换。只计查询必需数值数组，不计 STL 容器、训练器、堆管理或 Python 开销。容量通过实际对象反查。A2 在官方 64 位阶梯枚举每个名义预算到 13，采用同一布局和计费规则。B1 仍含官方 construct 中的 ID 列表、分配和数据复制，B2 另含 PCA 拟合、方差、DP 和旋转初始化。

### [RESQ 实现](https://github.com/mingyu-hkustgz/RESQ/tree/79ef6e1d242456a669c093b22814773512186971) · [MRQ 论文](https://www.vldb.org/pvldb/vol19/p1240-yang.pdf)

采用 script/RESQ 的 pca.py、ivf.py、resq.py 数学流程。全宽 sklearn PCA，最多前 1M 非零样本。在 XW 上求均值和方差，减均值。外部中心应用相同投影和均值，截取 B 维并按给定标签求到中心的欧氏距离。保留 seed 0 高斯 QR 转置、符号位、x0 和官方字节序。分块处理避免同时保留大批 FP64 临时矩阵。B 是投影二值码总位数。DEEP 和 GIST 以论文 128 为首档，含 GIST 仓库 320 档，DBpedia 首档 512，Cohere 为迁移测试。第二档与 MRQ+ 只做已确认范围。
include/ivf_res.h 的构造器接收指定标签与投影数据。按 bridge.py 在临时目录接出 load 中原有的 packed_start、pack_codes 和 Factor 初始化，u 固定为原生 0.5。修正临时对象释放匹配，按公共列表访问，导出 fast_scan 或 res_scan 的 tmp_dist。该值含残余维度能量、查询残余能量和旋转符号估计，尚未扣减剪枝界。与官方全列表搜索中的同位置逐行对照。候选排名禁用精确复排，数值不代表 MRQ 的最终原生 ANN 精度。两版均依赖全维未量化 FP32 投影做精排。MRQ+ 分成 B 与 D−B+1 两块，增加一项范数。另有原码、32 行打包副本、因子、x0、距离、ID、中心、旋转和 PCA。未定义唯一原空间解码，NMSE 留空。原生典型 K=4096 的训练与搜索在此换为外部 K=2000，不作原论文整系统复现。

### cuVS 与 SMQ

- P6 native_bridge.cu 调用固定分区桥接器，传入外部中心及非零标签，fast=false，逐次反查标签。B1 预先 prepare_quantization_on_gpu，计 quantize_on_gpu_only，之后另做短码转置。B2 直接 construct_on_gpu，包含转置与 ID 恢复。P9 解读 1+7 位、分簇转置位序、旋转中心和 extra factors。设 z 为减 127.5 的码，u 为旋转查询，c 为旋转中心，分数为 (1−‖c‖²+2u·c−f0−f1 u·z)/2。重构方向为 c−f1 z/2 再逆旋转。原生 LUT16 含查询查表近似，另列真实分数差，正式表示口径保留全精度点积。CUDA 清单按地址去重，临时工作区只计峰值。
- SMQ 使用 P8.5 自动切分、P7 的形状扩展及 P6-3 V5G。前段 FP16，中段 8 位 M1 和尾段 4 位 CF，FP32 评分和补偿。Gather 写入，低 nibble 对应较早维。中、尾码分别减 127.5、7.5 后乘 FP32 尺度。用 FP32 查询在分段变换空间求内积，加查询与中心的内积及舍入后偏置。GIST 使用 total，其余使用 head+delta。重构只逆变换并加中心，不把标量偏置当作向量。B1 包含现有检查、输出分配和融合倒排写，B2 从冻结中心标签重做排序、100K 未中心化 PCA、原折 V2-R、旋转、编码和布局。每次按原始字段哈希验收。
- Full FP16 只舍入原始向量，评分采用 FP32 查询和累加。B1 为半精度转换，B2 含排序与中心元数据。它是精度参照。
