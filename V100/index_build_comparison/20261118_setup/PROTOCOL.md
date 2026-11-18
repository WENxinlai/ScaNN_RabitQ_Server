# 六种方法的索引构建时间对比：已确认方案

状态：2026-11-18 用户回复“同意，按此范围后台运行”。本目录保留环境审计和协议；测量状态、日志和结果位于 `../20261118_formal_v1/`，以该目录 PROGRESS.json 为准。

## 目标与范围

为 SIFT、T2I、LAION 各 1M 数据补充 NeMo、SemHash、Google ScaNN CPU、cuVS IVF-Flat、IVF-PQ、IVF-RaBitQ 的准备时间。每方法/数据集在独立进程中 fresh build 三次，共 54 次；报告原始值、均值、标准差和中位数。历史 Ours/CAGRA/GGNN/Jasper 不重跑，引用时标明日期、输入来源和计时范围。

此轮衡量固定配置下的构建成本，不扫描搜索参数，不将结果称为相同 Recall 下的最优构建速度。NeMo 的输出是去重所需的中心和分区，应单列为“去重聚类与分区准备”，不能标成独立 ANN 索引。

## 已安装环境与入口

版本来自安装元数据，解释器版本已实际读取。尚未执行本轮 GPU 接入检查，安装元数据不等于正式测量成功。

| 方法 | 环境绝对路径 | 核对到的版本 | 现有入口/参考 |
|---|---|---|---|
| cuVS IVF-Flat / IVF-PQ | `/home/lwx/.conda/envs/cuvs_env` | Python 3.10.20、cuVS 26.2.0、CuPy 14.0.1 | `baseline/IVFFlatcuvs.py`、`baseline/IVFPQcuvs.py` |
| Google ScaNN CPU | `/home/lwx/.conda/envs/cuvs_env` | ScaNN 1.4.2 | `baseline/google_api1.py` |
| cuVS IVF-RaBitQ | `/home/lwx/.conda/envs/cuvs_bench_env` | Python 3.12.13；元数据 cuVS 26.4.0、cuvs-bench 26.6.0 | 本地 C++ `cuvs_rabitq/cpp/build/bench/ann/CUVS_IVF_RABITQ_ANN_BENCH` |
| NeMo Curator | `/home/lwx/.venvs/nemo_curator` | Python 3.11.2、NeMo 1.3.0、cuML 25.10.0 | `baseline/dedup_extensions/nemo_cached_adapter.py`；通过 `baseline/dedup_extensions/run.sh` 加载已验证 overlay 和动态库环境 |
| SemHash | `/home/lwx/.venvs/semhash_sift_20261111` | Python 3.11.2、SemHash 0.5.0、USearch 2.26.6 | `baseline/dedup_extensions/semhash_adapter.py` |

cuVS Python 进程应优先加载 `cuvs_env/lib`，避免系统 libstdc++ 版本不匹配。IVF-RaBitQ 当前没有可直接使用的 Python 包装；已确认现有可执行文件所需动态库均能解析，并链接至 `cuvs_bench_env`。其二进制哈希和 ldd 结果保存于 `ENVIRONMENT_AUDIT.json`，不能根据 Python 包版本推断二进制编译时源码版本。

## 已确认的固定参数

| 方法 | 构建参数 |
|---|---|
| NeMo | `n_clusters=2000, max_iter=300, tol=1e-4, random_state=100, init=k-means\|\|, n_init=1, fit_data_fraction=None`；已有 embedding，不生成 embedding、不执行 pairwise 去重 |
| SemHash | 官方 `from_embeddings` / USearch；`connectivity=16, expansion_add=128`，保留原始 FP32 embedding 与官方索引表示；生成记录 ID 的时间计入 |
| ScaNN | dot product；2000 叶子、1M 分区训练样本；`score_ah(2, anisotropic_quantization_threshold=0.2)`、`reorder(500)`；显式固定安装版本默认树训练 12 轮、AH 训练 10 轮；记录完整生成配置 |
| IVF-Flat | `n_lists=2000, metric=inner_product, kmeans_n_iters=300, kmeans_trainset_fraction=1, add_data_on_build=True`，沿用旧脚本 |
| IVF-PQ | `n_lists=2000, metric=inner_product, pq_bits=8, pq_dim=128/256/512`（对应 SIFT/T2I/LAION）；`kmeans_n_iters=20, kmeans_trainset_fraction=0.5, codebook_kind=subspace, add_data_on_build=True` |
| IVF-RaBitQ | `n_lists=2000, bits_per_dim=8, kmeans_n_iters=20, max_train_points_per_cluster=256, fast_quantize_flag=True`；记录实际距离实现和构建输入位置 |

IVF-PQ 的 8 bit 指每个子空间的码字 ID；T2I 的原始维度为 200、`pq_dim=256`，需要记录实际旋转/补齐维度与码长。不能把不同方法的“8 bit”笼统当作相同存储量。

SemHash 此处拟采用官方 M=16；此前部分去重速度图采用 M=4，不能把本轮 M=16 的构建时间当作 M=4 那条曲线的构建成本。IVF-Flat 300 轮与 IVF-PQ 20 轮、ScaNN 的不同训练样本量均应在最终表格旁披露。此轮不调参寻找更快构建配置。

## 数据、检查与计时

- 使用此前 ANNS 评测的同一 1M base、FP32 归一化结果；SIFT/T2I 参考 `baseline/benchmark_index_build.py:dataset`，LAION 复用其指向的已验证数据清单。正式运行前核对原始来源、形状和归一化数据哈希。不得加载现成索引代替 fresh build。
- 原始文件读取、共同归一化、模块导入、JIT、运行时初始化、最终审计不计入原生索引构建调用时间；GPU 构建边界必须同步。
- 分别报告原生构建调用时间、初始 CPU→GPU 传输、CPU 输入到查询/去重准备完成的总时间。算法内部发生的必要复制、重排、格式转换计入构建。
- IVF-RaBitQ 现有 C++ 包装器偏好主存输入；若复用该路径，它的构建调用会包含内部传输，不能当作纯 GPU 常驻输入时间。只能测量可明确辨认的边界，不通过相减估算内部传输。若增加设备输入驱动，保存驱动源码与实际调用参数。
- NeMo 分列 Ray 启动、输入序列化、官方 `KMeansStage`、分区准备，以及完整准备时间。官方阶段必需的内部读写计入；备份、指纹检查、审计和清理耗时单列，不混入算法成本。不能直接将旧 `CachedNeMoRunner.preparation.build_s` 当作净构建时间：其中还包含保存与指纹等步骤。
- ScaNN 包含分区训练、AH 训练/编码、精排所需数据准备；SemHash 包含记录与 USearch 索引准备。CPU 方法限制 8 个逻辑核，并保存亲和性和线程设置。
- 建成后在计时外核验索引规模、参数、有限数值和小批查询的有效 ID；NeMo 核验中心与分区覆盖所有输入 ID。此轮不扫描 QPS–Recall，也不以少量有效输出证明达到特定 Recall。GT 不参与构建计时；不作等 Recall 结论。

## 后台执行与产物

审计时第 4、5 张 V100 空闲；正式启动前重新检查，只选择其中一张空闲卡，各方法/数据集串行运行。记录 GPU UUID；每项任务启动前检查外部进程，忙碌时等待。所有任务使用独立进程，CPU 方法同样串行。用户其他任务不停止、不迁移。

用户确认后先完成接入检查，再以独立 session 的后台队列运行；保存队列 PID、当前任务 PID、逐任务日志、进度 JSON、失败原因和原始结果。失败项明确保留，不以零秒填表，也不自动覆盖旧结果。大型临时文件放 `.cache/`，不提交数据集/索引/第三方源码。输出仅 PNG 与 CSV/JSON/Markdown。

## 接入实现细化（不改变已确认构建参数）

- IVF-RaBitQ 新增小型驱动 `baseline/index_build_comparison/rabitq_build.cu`，链接已有本地静态库，先上传归一化FP32输入再调用设备输入build；因此本轮可直接分列初始分配/H2D和GPU输入构建时间，不需要推测旧benchmark内部传输。编译在正式计时前完成。
- NeMo复用官方KMeansStage与已验证环境，准备CPU分区和GPU中心路由器。Ray集群启动时间独立保存；另提供 `cold_host_to_ready_s` 将启动成本加回。主准备时间包含输入Parquet序列化、官方工作流及静态布局。官方流水线内部actor创建/清理及ray.shutdown计入原生调用；外部显式client.stop、索引审计/保存、临时文件清理在计时之外，不能把原生工作流时间称为纯KMeans核时间。
- 小规模门槛使用4096条、32簇和3轮，目的是检查完整构建调用/输出有效性；其耗时不混入正式结果。额外检查T2I200维与LAION512维下IVF-PQ/RaBitQ的维度处理。正式规模与参数保持上表。
- cuVS IVF-Flat安装版本无Python行数属性，在计时外读取本次序列化快照的行数头核验1M规模，检查后移除该快照；不将序列化审计算作build。

当前 `/home/lwx` 可用约 55 GiB，按串行运行安排中间文件生命周期；启动每项任务前检查空间。先根据首次成功构建的实测墙钟更新剩余时间估计，不能用历史十几秒 ANN 构建时间推断 NeMo 工作流和 CPU 方法的总队列耗时。
