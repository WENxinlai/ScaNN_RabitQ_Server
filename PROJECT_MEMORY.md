# GPU ANNS 项目记忆

更新日期：2026-12-01。工作目录：`/home/lwx/`。本文用于后续科研讨论、代码修改和实验分析的上下文恢复。

**Similarity join优势验证（2026-10-23）：** 已完成T2I/SIFT阶段分析、T2I融合top10、16/32-query共享消融，以及T2I Ours/CAGRA首轮显存比较（第18节）。计划 `baseline/SIMILARITY_JOIN_ADVANTAGE_PLAN.md`。T2I两侧Recall≥.95，Ours释放无用原向量后常驻活跃分配272.44MiB、CAGRA885.01MiB；查询峰值更低，但构建峰值更高（9267.18/1770.02MiB），不能宣称全面省显存。PyTorch预留池仍约9924MiB，尚未优化生产释放策略。未改生产kernel；本轮只重测T2I两个固定CAGRA点，未重扫曲线。cuVS IVF-RaBitQ同口径显存接入仍待完成。

**新增任务（2026-10-22）：** 用户已确认开始固定历史库的增量阈值去重规则验证与独立校准，比较 Ours 与官方 NeMo Curator；详见第17节及 `baseline/incremental_dedup/PROTOCOL.md`。本任务优先采用用户最新确认的现有 base/query 文件。正式速度扫描等待校准后锁定 tau 和 NeMo pairwise_batch_size；不沿用09-30自写cross-only适配器或旧ANNS计时。

**当前状态（2026-10-11）：** 查询优化第十三轮已完成，用户决定本阶段优化暂告一段落，准备组会汇报；未经后续指示不再启动新优化或profiling。最新结果在`V100/query_optimization/20261011_routing_transfer/`，SIFT小batch沿用第十二轮。相对固定同索引Original的全预算QPS中位倍率：SIFT小/大3.348×/3.877×、T2I小/大2.434×/2.756×、LAION小/大4.141×/3.915×；ID/分数/Recall一致。已接纳配置与原版均保留，启用方式见`baseline/query_kernels/README.md`接纳表。CAGRA为历史数据，SIFT小batch仍有差距，未宣称全场景严格等Recall胜出。

**此前建索引进度（2026-09-21）：** 建索引优化第二阶段LAION 1M增量更新评测已完成：完整构建32.208s，较同场旧batched42.548s减少24.3%，仍慢于历史CAGRA24.936s。查询曲线总体接近，有小幅Recall和吞吐回退；默认仍为reference。详情见 [优化计划](baseline/INDEX_BUILD_OPTIMIZATION_PLAN.md) 第10.3节。第一阶段三数据集结果保留在第9节；NeMo状态保留在本文第12节。

**产物约定（2026-09-14）：** 后续图片仅生成PNG，不再生成PDF副本；已有历史图片/PDF保留。本轮新增 `V100/anns_confirmed/QPS_RECALL_CLEAN.png`：横轴 `recall@10`、纵轴 `QPS`、图例 `Ours`，不显示faint raw points，仅保留原有实测Pareto曲线及其标记。原 `QPS_RECALL.png` 保持不变。使用 `draw/draw_anns_confirmed.py --qps-only` 可仅生成新版图；数据、运行选择与前沿筛选规则均沿用原版，本次未重跑性能评测。

**当前优先约定（2026-09-12，用户已确认开始）：** 只比较 Ours、CAGRA、GGNN；SIFT/T2I各1M base，独立query文件前1000/10000条；统一cosine并重算精确GT。建索引耗时单独报告，查询计时参照 `benchmark_qps_recall_cuda_manual`，预热2次＋3×3平均，GPU top-10，不含初始传输/结果回传，目标展示Recall 0.85–0.99。用户已明确批准该方案及参数预扫/细化，无需重复确认同一范围。改变口径仍须先确认。第9节旧self-join仅为探索记录。新入口 `baseline/benchmark_anns_confirmed.py`，启动器 `baseline/run_anns_confirmed.sh`，结果使用独立的 `V100/anns_confirmed/` 目录。

证据约定：**用户确认**指本次提供的研究背景与数据集定位；**代码核对**指当前磁盘实现；**日志核对**指已有 JSON，不代表本次重新运行；**图示观察**指用户提供的两张图，数值仅作近似；**待验证**不作为已证明结论。

**同日补充授权：** 首轮T2I CAGRA在itopk≤256时最高Recall约0.973–0.975，用户随后明确同意保持其余口径与构建参数不变，扩展itopk=512/1024、max_iterations=64/128/256/auto、search_width=1/2/4，寻找0.99附近的实测点。此扩展已获批准。首轮结果仍保留；SIFT初步图为 `V100/anns_confirmed/PRELIMINARY_SIFT_QPS_RECALL.png`，不是最终双数据集验收图。

## 1. 研究定位与核心结论

- 用户确认：实现了 **ScaNN 思路的 IVF 分区 + RaBitQ 8-bit 量化 + CUDA 优化 GPU 搜索**。分区建索引以纯 PyTorch 实现；纯 PyTorch 不等于 CPU 建索引，当前实现使用 CUDA 张量。
- 主要研究现象：大 batch 查询下具有明显的 QPS–Recall 优势。当前重点是 batch=1,000、10,000，评价指标为 Recall@10 与 QPS。
- 主要对标：cuVS IVF-RaBitQ，图中名称为 `cuVS-RaBitQ-lut16`。用户补充确认：当前 GPU baseline 统一使用 cuVS 框架，包括 IVF-Flat、IVF-PQ（也设置为 8-bit）和 IVF-RaBitQ；另外比较 Google 官方 ScaNN，当前结果标签为 `ScaNN_CPU_parallel`。Google ScaNN 是独立实现，不属于 cuVS。
- IVF-PQ 的 8-bit 对应代码中的 `pq_bits=8`（每个 PQ 子量化器的编码位数）；RaBitQ 的 8-bit 是每维位数。比较内存占用时还要核对 `pq_dim`、补齐维度与辅助存储，不能仅凭都叫 8-bit 就认定总存储完全相同。
- 数据集分工：Text2Image/T2I 为 OOD；SIFT 为非 OOD。这是用户对实验的定位，本次未另外进行分布差异检验。
- 已有结果支持“在所测数据、batch 和一定召回区间具有吞吐优势”。不能扩展为所有召回区间、所有 batch 或所有数据集均占优；现有曲线在约 0.982 附近开始表现出明显的召回饱和。
- 当前实现是将各向异性聚类用于粗分区，再结合 Extended RaBitQ 与自定义 GPU 搜索；不应直接称为完整复现官方 ScaNN 系统，也不应未经验证就宣称完整继承论文的全部理论保证。

## 2. 文献锚点

1. **ScaNN / AVQ**：Ruiqi Guo 等，*Accelerating Large-Scale Inference with Anisotropic Vector Quantization*，ICML 2020。各向异性损失对残差平行分量与正交分量施加不同权重，是当前聚类实现的背景。[PMLR 论文页](https://proceedings.mlr.press/v119/guo20h.html)。
2. **Extended RaBitQ**：Jianyang Gao 等，*Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search*，SIGMOD 2025；预印本于 2024 年发布。它扩展 RaBitQ 以支持更多存储空间与更高精度之间的权衡。[预印本](https://arxiv.org/abs/2409.09913)、[作者代码库与 SIGMOD 2025 标注](https://github.com/VectorDB-NTU/Extended-RaBitQ)。
3. **主要 baseline**：Jifan Shi 等，*GPU-Native Approximate Nearest Neighbor Search with IVF-RaBitQ: Fast Index Build and Search*，arXiv:2602.23999，2026。论文面向 GPU 上的 IVF-RaBitQ 建索引与搜索，并集成 cuVS。[论文页](https://arxiv.org/abs/2602.23999)。本次核对时论文有 2026-08-28 的 v2；本地 benchmark 的版本以日志为准，不能用论文最新版替代本地版本记录。

## 3. 优先阅读的文件与数据

以下路径均相对 `/home/lwx/`；用户指定根目录文件为主要实现，不要优先使用同名副本。

| 路径 | 角色 / 已知事实 |
|---|---|
| `scann_indexing.py` | 各向异性 k-means / IVF 分区，包含旧的 PyTorch 搜索辅助函数 |
| `gemini_quantize.py` | `ExtendedRaBitQQuantizer`，旋转、残差归一化、8-bit 编码及校正参数 |
| `integration_copy.py` | 当前 GPU 搜索主入口，内嵌 CUDA/C++、调度器、计时与 Recall 评估 |
| `draw/` | 读取 JSON 绘制 QPS–Recall 曲线 |
| `baseline/` | 当前 baseline 入口为 cuVS IVF-Flat / IVF-PQ（8-bit）与 Google 官方 ScaNN CPU；目录中的 Faiss IVF / IVF-PQ 脚本是已有文件，不代表当前主对比采用 Faiss |
| `V100/` | 用户指定的当前实验结果目录；包含主结果、`log1` 版本及 batch=100 的变体和消融 |
| `Text2Image/` | OOD 数据集；`base.1M.fbin`、`query.public.100K.fbin`、`my_groundtruth.ibin` |
| `kmeans_cache.pt` | 用户确认对应 Text2Image 的分区缓存，约 7.47 GiB |
| `SIFT/` | 非 OOD 数据集；原始 fvecs/ivecs 和转换后的 fbin/ibin 均存在 |
| `kmeans_cache_sift.pt` | 用户确认对应 SIFT 的分区缓存，约 20.21 MiB |
| `cuvs_rabitq/` | 为追溯主要 baseline 补充定位到的 cuVS 源码、配置及原始 benchmark JSON |

`mysrc/`、`rabitq/` 等有同名或近似实现，当前不作为主版本。其他代码暂时降低优先级。

**数据规模（读取文件头 / fvecs 文件大小核对）：**

| 数据集 | 数据库 | 完整查询集 | ground truth | 量化补齐维度 |
|---|---|---|---|---|
| Text2Image | 1,000,000 × 200 | 100,000 × 200 | 100,000 × 100 | 256 |
| SIFT | 1,000,000 × 128 | 10,000 × 128 | 10,000 × 100 | 128 |

SIFT 另有 `sift_query_1k.fbin` 与 `sift_groundtruth_1k.ibin`，分别为 1,000×128、1,000×100。本次仅核对尺寸，未逐元素验证格式转换文件的一致性。

## 4. 实现架构与数据流

```text
数据库向量 → 逐行 L2 归一化
  → PyTorch 各向异性 k-means → centers / assignments / inverted_index
  → 补齐维度 + 正交旋转 + 簇残差归一化
  → RaBitQ uint8 codes + scales + residual norms
  → 按 assignments 排序，使同簇编码连续存放，并保留原始 ID

查询 → 查询预处理 / 补齐 / 旋转
  → 与旋转后中心计算内积，选择 top_c 个簇
  → 按簇聚合 query–cluster 任务
  → CUDA 批量评分 + 簇内 top-k
  → PyTorch 跨簇 top-k 合并 → 原始数据库 ID → Recall@10
```

### 4.1 IVF 分区：`scann_indexing.py`

- 主函数：`kmeans_anisotropic_memory_efficient`。
- `compute_eta` 计算 `eta = (T² / ||x||²) / ((1 - T² / ||x||²) / (d - 1))`。
- `compute_anisotropic_loss_batch_optim_chunked` 用内积展开残差平方范数和平行损失，最小化 `eta * parallel_loss + perpendicular_loss`，不显式构造完整 N×C×D 残差。
- 数据 batch=1,000、簇 chunk=500；仍有 N×cluster_chunk 大小的中间 loss 张量。
- `update_cluster_centers` 按簇求解线性系统，优先 Cholesky，失败时回退 `torch.linalg.solve`，使用 `1e-8` 正则项。代码取 `eta_tensor[0]` 作为更新阶段的共同 eta；这与主流程先归一化数据库的假设有关，后续改为未归一化数据时需重新检查。
- 当前主程序选用 T2I，`num_clusters=2000, max_iters=100, T=0.1`，随机种子 100。缓存读取/保存示例目前是注释，直接运行将重新聚类，不能假定会自动写出用户指定缓存。
- 函数返回 `centers, assignments, inverted_index, losses`。缓存序列化元数据已核对有 `centers / assignments / inverted_index`，并含 `cuda:0` 存储标记；本次未把完整缓存加载到 GPU，也未验证缓存训练参数和张量内容。当前脚本参数不能倒推为既有缓存的生成参数。

### 4.2 量化：`gemini_quantize.py`

- `ExtendedRaBitQQuantizer(dim, ex_bits=8, device='cuda', rounding_mode='floor')`。
- `D = ceil(dim / 64) * 64`；用随机高斯矩阵 QR 分解生成正交矩阵 `P=Q.T`，种子 100。
- 对每条向量：旋转后残差 `r=(x-c)P`，保存 `norm=||r||₂`，对单位残差进行编码。
- `find_optimal_t_grid_search` 默认每向量 128 个候选 t，以与单位残差方向的对齐程度选取缩放；`quantize_batch` 默认 chunk=5,000。
- 8-bit Offset Binary：正分量编码为 `128+k`，负分量为 `127-k`，`k∈[0,127]`；中心化恢复值是 `code-127.5`。
- `scale = 1 / Σ((k+0.5) * |单位残差|)`；返回 `(codes, scales, norms)`，编码类型 uint8。
- 当前默认 `floor`，可选 `round`；搜索入口通过 `RABITQ_ROUNDING_MODE` 与 `RABITQ_NUM_CANDIDATES` 配置。t 的候选评估本身仍使用 floor。
- 实现中 `128/127/255` 映射写死，不能仅修改 `ex_bits` 就认为任意 bit-width 已受支持。
- 此处 8-bit 是每维 8 bit，并非每向量 8 bit。仅编码主体为 T2I 256 bytes/vector、SIFT 128 bytes/vector，此外还有 scales、norms、ID、中心及旋转矩阵等开销。

### 4.3 GPU 搜索：`integration_copy.py`

- `torch.utils.cpp_extension.load_inline` 在模块加载时编译内嵌 CUDA，扩展名 `custom_rabitq_kernel_adaptive`。
- 数据按 `argsort(assignments)` 重排；`bincount(..., minlength=num_clusters)` 与前缀和生成包括空簇的偏移，`original_indices_reordered` 用于恢复原始 ID。
- `full_pipeline_search` 负责粗排、query bias、调用搜索及最终合并；`search_with_precomputed_inputs` 是粗排结果已准备好的搜索子流程。
- `optimized_search` 将 query–cluster 对按簇排序，使同簇的多个查询共同访问编码。
- `kernel_fused_topk`：每 block 128 threads / 4 warps；每轮最多 64 个查询、16 条数据库编码；uint8 编码转为 shared-memory FP16，使用 16×16×16 WMMA，FP32 累加。融合校正评分与簇内 top-k，再写出 `Nq × (top_c*k)` 的候选供最终合并。
- `kernel_dense_offset`：较大 k 的备用路径，输出紧凑候选评分后合并。Python 在 `k<=32` 时走 fused；C++ 原先仅实例化 k=10、20、30，2026-09-11 为 k=10 self-join 添加 k=11（多取一条后排除自身）。不要按注释推断所有小 k 均支持。
- 评分公式（实数理想形式）：

  `score(q,x) ≈ <qP,cP> + norm(x-c) * scale(x) * (<qP,code(x)> - 127.5*Σ(qP))`。

  实际 queries、旋转矩阵、scales、norms、bias 等使用 FP16，WMMA 累加与部分输出为 FP32；这些精度选择可能影响高召回，尚未做归因。
- 主搜索路径未看到原始向量 rerank；最后合并的是量化估计分数。
- 大 batch 下按簇共享编码读取和 WMMA 计算是合理的性能解释，属于基于代码的推断；尚无本次 profiling 或消融证明各部分贡献。

## 5. 运行配置与计时口径

### 5.1 服务器与 Conda 环境

- 用户确认：当前实验服务器配备 **8 张 NVIDIA Tesla V100 GPU**。2026-09-11 通过 `nvidia-smi` 核对到设备编号 0–7，均为 Tesla V100-SXM2-32GB。除非实验明确采用多卡实现，单次运行使用了哪张卡仍应由日志、`CUDA_VISIBLE_DEVICES` 或运行命令确认，不能仅凭服务器有 8 卡就称为 8 卡并行结果。
- `TCR`：路径 `/home/lwx/.conda/envs/TCR`，用于运行本项目自己的 ScaNN 分区 + Extended RaBitQ + CUDA 搜索代码。当前解释器已核对为 Python 3.10.20。
- `cuvs_env`：路径 `/home/lwx/.conda/envs/cuvs_env`，用于运行大部分 baseline，已知包括 cuVS IVF-Flat 和 cuVS IVF-PQ。当前解释器已核对为 Python 3.10.20。
- `cuvs_bench_env`：路径 `/home/lwx/.conda/envs/cuvs_bench_env`，用户判断它应是编译和运行本地 `cuvs_rabitq/` 源码的环境。当前解释器已核对为 Python 3.12.13；具体二进制所链接的库版本仍应结合构建日志或 benchmark JSON 确认，因此暂不把“应该是”提升为完全验证的事实。
- 后续运行时优先直接使用对应环境的绝对解释器路径，例如 `/home/lwx/.conda/envs/TCR/bin/python`，避免非交互 shell 中 `conda` 未初始化或错误调用系统 Python。新增 baseline 前先在 `cuvs_env` 检查 API；涉及本地修改版 cuVS / IVF-RaBitQ benchmark 时优先检查 `cuvs_bench_env`。
- 实测 `cuvs_env` 中为 cuVS 26.02.000、CuPy 14.0.1；导入需使 `LD_LIBRARY_PATH` 优先包含该环境的 `lib`，否则系统 libstdc++ 缺少 RMM 所需的 `CXXABI_1.3.15`。新增 `baseline/run_similarity_join.sh` 负责选择环境、库路径、CUDA_HOME 和进程启动前的 GPU 可见性。

### 5.2 当前搜索 benchmark

- 当前 `integration_copy.py` 主入口：SIFT 全库、前 10,000 queries、逐行归一化 database 与 queries、`TARGET_K=10`、读取 `kmeans_cache_sift.pt`、8-bit/floor/128 candidates，输出 `V100/QPS_recall_SIFT_recall10_batch10000_log/Ours.json`。
- benchmark 默认 `topc` 扫描：`20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,768,1024`。主入口的 `TOP_C=60` 不控制这个自动扫描。
- `benchmark_qps_recall_cuda_manual` 默认 M=3、N=3，warm-up 后以 `perf_counter` 配合 CUDA 同步测量。
- `avg_time_gpu_s / qps_gpu`：已提供粗排结果和 bias 的搜索调度、kernel 与最终合并。它是同步墙钟测量，不是纯 CUDA kernel event 时间。
- `avg_time_search_pipeline_s`：旋转后查询的粗排 + bias + 搜索 + 最终合并。
- `avg_time_query_preprocess_s`：FP16 转换 / padding / rotation，独立测量后复用于各 topc。
- `avg_time_e2e_s = avg_time_query_preprocess_s + avg_time_search_pipeline_s`；`qps = qps_e2e = Nq / avg_time_e2e_s`。这是分段计时相加的端到端口径；不包括文件读取、CPU→GPU 搬运、数据库建索引、量化，也不包括主入口提前完成的查询归一化。
- SIFT 主日志保存上述细分字段。T2I 主 `*_log/Ours.json` 只有 `topc / avg_time_s / qps / recall@10`；`*_log1/Ours.json` 有细分字段。旧结果不能仅凭当前代码认定计时边界完全一致。
- 初始代码写死 `-arch=sm_86`，且在部分 CUDA 初始化后覆盖 `CUDA_VISIBLE_DEVICES='6'`。2026-09-11 的 self-join 适配已移除两处硬编码，使用进程启动前的 GPU 选择和 PyTorch 的实际架构检测；V100 编译产物已核对包含 `sm_70`，并完成小规模 GPU 验证。历史 JSON 不因此变成新代码的复现结果。

## 6. 当前实验事实

### 6.1 用户图示

- ![alt text](3267473a227d97b2d6de0b0a8d67f7f0.png)
![alt text](image.png)
- ![alt text](32e11c3218a013c68a931471b632a1f9.png)

### 6.2 V100 主日志中的代表点

来源：`V100/QPS_recall_{T2I|SIFT}_recall10_batch{1000|10000}_log/` 下各方法 JSON。

下表对每个召回阈值，从各方法**已有离散点**中选取满足 Recall≥阈值的最高 QPS；没有插值。括号内为实际 Recall，QPS 四舍五入。不同方法括号中的 Recall 不完全相同，不能把这些行称为严格等召回实验。

| 数据集 | batch | Recall 阈值 | Ours QPS（Recall） | IVF-Flat cuVS QPS（Recall） | ScaNN CPU parallel QPS（Recall） |
|---|---:|---:|---:|---:|---:|
| T2I | 1,000 | 0.95 | 136,368（0.9535） | 35,014（0.9532） | 20,182（0.9528） |
| T2I | 1,000 | 0.97 | 98,189（0.9701） | 21,753（0.9718） | 10,620（0.9812） |
| T2I | 1,000 | 0.98 | 35,235（0.9802） | 14,491（0.9810） | 10,620（0.9812） |
| T2I | 10,000 | 0.95 | 235,942（0.95172） | 38,747（0.95000） | 37,359（0.95495） |
| T2I | 10,000 | 0.97 | 130,437（0.97004） | 23,871（0.97008） | 31,925（0.97258） |
| T2I | 10,000 | 0.98 | 47,104（0.98005） | 15,278（0.98282） | 26,729（0.98252） |
| SIFT | 1,000 | 0.95 | 250,326（0.9559） | 53,871（0.9560） | 44,145（0.9516） |
| SIFT | 1,000 | 0.97 | 209,015（0.9736） | 38,490（0.9733） | 36,512（0.9741） |
| SIFT | 1,000 | 0.98 | 151,127（0.9807） | 30,342（0.9819） | 33,448（0.9801） |
| SIFT | 10,000 | 0.95 | 453,683（0.95890） | 59,463（0.95660） | 76,541（0.95557） |
| SIFT | 10,000 | 0.97 | 309,953（0.97328） | 42,274（0.97424） | 71,815（0.97139） |
| SIFT | 10,000 | 0.98 | 192,860（0.98033） | 33,248（0.98184） | 62,563（0.98192） |

Ours 在 topc=1,024 的最后记录：T2I batch=1,000 / 10,000 分别为 Recall 0.98200 / 0.98191；SIFT 分别为 0.98270 / 0.98279。四组主日志均没有达到 0.99 的点。这是已测扫描范围的结果，不能直接当作算法理论召回上限。

IVF-PQ 主日志的已测召回范围明显较低：T2I 末点约 0.9614 / 0.96373；SIFT 约 0.9204 / 0.91392。不能在其未覆盖的召回段计算直接速度比。

### 6.3 cuVS IVF-RaBitQ 的来源追溯

`V100/` 的四个主要对比目录中目前没有独立的 cuVS-RaBitQ JSON。补充定位到：

- `cuvs_rabitq/results_SIFT1k_search_throughput.json`：包含 quant4 与 lut16；筛选 `label=mode="lut16"`、k=10、n_queries=1,000。约 Recall 0.8942 时 236,531 QPS，与图中棕线相符。Recall≥0.98 的最佳已测点为 0.9824 / 139,954 QPS。
- `cuvs_rabitq/debug_batch10000_results.json`：SIFT、lut16、n_queries=10,000；约 0.88314 / 444,988 QPS，与图中棕线相符。Recall≥0.98 的最佳已测点为 0.98246 / 205,999 QPS；Recall≥0.99 为 0.99087 / 145,866 QPS。
- 上述两份是与图形相符的候选来源；尚未找到生成用户附图的完整脚本，故不声称已经证明图与日志的一一绑定。
- `cuvs_rabitq/sift.json`、`sift1k.json` 当前配置：euclidean、nlist=2,000、niter=100、bits_per_dim=8、no_refine、fast_quantize_flag=false，扫描 quant4/lut16。读取历史日志时仍应核对其自己的配置记录。
- `cuvs_rabitq/results_T2I1w_search_throughput.json`：T2I、inner_product、lut16、batch=10,000；最后记录 Recall=0.8159，未覆盖图 1 的高召回区间。这只是该次运行结果，原因未查明，不能推论为 cuVS-RaBitQ 在 OOD 上的固有上限。
- `results_SIFT_search_lantency0.json` 属于另一历史配置，记录包含 nlist4096，不能按相近文件名混用。
- baseline 原始 JSON 使用 Google Benchmark 格式：`context` 存环境与命令；`benchmarks` 的每行有 `Recall / items_per_second / n_queries / k / nprobe / label` 等。绘图前要筛选 mode、batch、k 与配置，不能把 quant4/lut16 混成一条曲线。
- `results_SIFT1k_search_throughput.json` 明确记录 Tesla V100-SXM2-32GB、cuVS `v26.02.00a-346-g52793fc8-dirty`、CUDA runtime 12.4。这只直接证明对应 baseline 的环境；其他结果需各自追溯。

## 7. 后续解释结果时必须保留的边界

1. **SIFT 度量存在差异。** Ours 使用归一化内积；cuVS-RaBitQ SIFT 配置使用原始向量 euclidean。归一化后 L2 与内积排序的等价性，不能用于声称与原始 SIFT L2 排序完全等价。
2. **精确检索诊断与 ANN 饱和是两个现象。** SIFT 主日志 `exact_baseline.metric=exact_normalized_ip_cosine`，相对提供的 GT，batch=1,000 时 Recall=0.9918，batch=10,000 时 0.9921；对应 Ours 末点约 0.9827 / 0.98279。函数名虽然含 upper_bound，该值应理解为该度量下精确结果与现有 GT 的一致率，不是所有近似算法对原 GT 的数学上界。
3. **尚未分解召回损失来源。** 可能涉及度量/GT、粗分区覆盖、量化估计与 FP16 运算，但没有证据把差距全部归因于某项。topc 扫描最多 1,024，也不是默认 2,000 簇的全探测。
4. **batch 与查询集合同时变化。** 当前主入口取前 N 条查询；1,000 与 10,000 的对比未固定为同一完整查询集上仅改变分批方式。吞吐扩大现象已观察到，精确扩展比仍需控制变量。
5. **图与脚本版本要核对。** 当前 `draw/drawpic_T2I_1000.py`、`drawpic_T2I_10000.py` 指向 `../224/...`，而非 `V100/`；目录内还包含 webvid 与 batch=100 脚本，未定位到专用 SIFT 作图脚本。不要直接运行旧绘图脚本后声称重现了这两张图。
6. **区分结果版本。** `*_log1` 与 `*_log` 数值/字段可能不同；batch=100 下有 dualpath、dynamic_topc、workspace 等多种变体与消融。本次没有分析这些变体，不能与大 batch 主线混用。
7. **归因与论文主张仍待后续实验。** 当前没有在本次任务中验证建索引速度优势、内存总体优势、统计显著性，或分区/量化/kernel 各自贡献。

## 8. 后续工作约定

- 用户已指定 GitHub 仓库：`https://github.com/WENxinlai/ScaNN_RabitQ_Server.git`。版本管理范围为三个核心 Python 文件、`draw/`、`baseline/`、`V100/`，以及项目记忆和维护说明；不纳入原始数据集、`.pt` 缓存或整个 cuVS 源码目录。
- 用户要求：之后每次修改关键代码，都要在完成相应检查后提交 Git，以便回溯。按一次完整任务组织提交，提交说明记录修改目的与验证方式。完成提交后同步到上述远端；遇到认证或网络阻塞时保留本地提交并明确报告，不能声称远端已同步。不自动 force push 或改写已发布历史。
- 本地维护规则写入根目录 `AGENTS.md`，仓库范围由根目录白名单式 `.gitignore` 限定；不要用 `git add -f` 纳入未授权的其他工作目录文件。
- 恢复上下文时先读本文，再按任务读取三个核心文件及对应日志；保留用户指定的研究重点。
- 默认沿用 T2I→`kmeans_cache.pt`、SIFT→`kmeans_cache_sift.pt` 的映射；切换数据集时同时核对维度、归一化、GT、缓存、查询数量、输出目录。
- 对结果作精确比较时，优先引用明确路径、配置与计时口径的原始 JSON；图中估读值单独标注。
- 在新的结论后补充证据路径、日期和验证方法；不要将候选解释改写成既定事实。
- 初次创建本文时仅核对既有代码、元数据、JSON 与文献；后续新增实验和代码变动以对应章节、结果路径和 Git 提交为准。

## 9. 新研究方向：Similarity Join / Semantic Deduplication

- 用户提出将已有 GPU kernel 用于 Similarity Join / Semantic Deduplication。近期任务是跑通 CAGRA 等 GPU 图构建方法，比较建索引＋全库查询的总成本；后续计划与 NVIDIA NeMo Curator 比较聚类到去重的总成本。
- 用户进一步明确本阶段验收包含 **Ours、CAGRA 和其他 graph-based baseline 的 QPS–Recall 图**。因此补充接入有独立查询阶段的 GGNN；NN-Descent 只在包含建图的吞吐/耗时图中比较，不能把其图提取速率标为搜索 QPS。
- 首轮任务是 cosine、k=10 的 directed kNN self-join，每个 base 向量查询同一 base，输出 N×10 个不同且不含自身的邻居 ID。SIFT/T2I 使用前 100k 和全 1M base；所有 batch 配置都查询全部 N 条，因此不同 batch 不改变查询集合。
- T2I base→base 不包含原来的跨模态 OOD 查询分布；原 query→base 实验与新的 self-join 结果必须分开。原始 ground-truth 文件不能评估 self-join。
- baseline 首选已安装的 cuVS CAGRA、NN-Descent，补充 IVF-Flat 与 100k 规模 brute-force 精确对照。CAGRA 测建导航索引后全库查询，不能把其剪枝后的导航图当成 top-k 图；NN-Descent 直接输出邻居图并计入提取/候选选择成本。
- GGNN 作者当前实现已编译为 V100 sm_70 并完成小规模 self-join 验证；正式结果与独立查询曲线见下述记录。Tagore 仅定位了开源实现，尚未安装或测量。
- 统一脚本：`baseline/benchmark_similarity_join.py`；环境入口：`baseline/run_similarity_join.sh`；顺序运行套件：`baseline/run_similarity_join_suite.sh`；语义检查：`baseline/test_similarity_join.py`；作图汇总：`draw/draw_similarity_join.py`。详细协议、复现命令和来源见 `baseline/SIMILARITY_JOIN.md`。
- 结果目录：`V100/similarity_join/`。精确 GT 和可选完整图放在不入 Git 的 `.cache/similarity_join/`。GT 在全选定 base 上做 FP32 精确搜索，关闭 TF32，并随机抽样 2,048 条 base 查询评估 Recall；全图仍检查 ID 合法、排除自身和无重复边。
- 时间口径：归一化数据已在 GPU 上之后，fresh build＋全 N self-join＋CPU 内存中的 int32 邻居图；排除 GT、验证、文件 IO、初始预处理/传输和 JIT。Ours 重新聚类＋量化，不把旧 `.pt` 缓存作为零成本索引。Build 单次测量，join 为 warm-up 后 3 次全量运行的中位数。
- 单机使用一张 V100（默认 GPU 0），不是 8 卡并行结果。记录源代码 hash、数据 hash、环境版本与完整参数，避免把旧提交号当成运行中未提交代码的唯一版本依据。
- 阈值 self-similarity join 和 fixed-k self-join 不等价：高密度重复簇中固定 k 可能遗漏满足阈值的边。Semantic Deduplication 还需定义保留/删除策略并评估去重决策召回；NeMo Curator 的簇内两两相似度与保留规则不能直接以 kNN graph Recall 替代。本轮尚未运行 NeMo 去重实验。

### 9.1 首轮实际运行结论（2026-09-11）

- cuVS/Ours 正式套件已完成 26 份 JSON：SIFT/T2I × 100k/1M，CAGRA 和 NN-Descent 各 degree32/64，加 IVF-Flat、Ours；brute-force 只在 100k 上运行。每份覆盖 batch1000/10000，join 重复3次。Recall 和全图有效性检查使用每配置最后一次的图，计时用三次中位数。
- 百万规模、batch10000、按 Recall≥0.95 选择已测最低总耗时点：SIFT 的 Ours 为 229.144 s / Recall0.95317，CAGRA degree32 为19.318 s / 0.99189，NN-Descent degree32 为15.418 s / 0.99946；T2I 对应为242.690 s / 0.97236、21.211 s / 0.98579、19.204 s / 0.99980。实际召回不同，不是严格等召回比较。
- Ours 的百万 SIFT/T2I 聚类分别为225.500/237.714 s，是总成本的主要部分。当前扫描最大 Recall 分别约0.98535/0.99312，不能宣称为理论上限。
- 查询优势在部分 IVF-Flat 对比中仍存在：T2I 1M、batch10000、相近 Recall≈0.972，Ours join2.262 s，IVF-Flat8.167 s，约3.61倍。**本轮结果没有证明 Ours 对 CAGRA 的查询或一次性 self-join 端到端优势。** 原来的跨集合 OOD 结果不能替代这项新实验。
- 100k 上 brute-force 的一次性总耗时小于本轮 CAGRA/NN-Descent/Ours；该小规模观察不能外推为任意 N 下最优。未测试 1M brute-force 全图，也未测 peak GPU memory。
- GGNN 脚本为 `baseline/benchmark_ggnn_join.py`、`run_ggnn_join.sh`、`run_ggnn_join_suite.sh`。作者源码 commit `2d03b36362bc824e37099092eabb95172ec18b64`，Python包0.9.0，安装在忽略的 `.cache/similarity_join/ggnn-python`。仅调整构建配置兼容 CMake4 和限定4线程，未改算法代码；运行使用 TCR。不要误称为论文对应的旧 release_0.5 版本。
- 验收图：`V100/similarity_join/GRAPH_QPS_RECALL_{100000|1000000}.png/.pdf`，由 `draw/draw_graph_qps.py` 生成。比较 Ours/CAGRA/GGNN，行=SIFT/T2I，列=batch1000/10000。`comparison_batch*.png/.pdf` 另包含 NN-Descent 的端到端构图吞吐/耗时。
- 详细解释见 `V100/similarity_join/REPORT.md`，原始点见各数据集目录 JSON；自动汇总见 `SUMMARY_batch*.md`。测量为共享服务器上的单卡墙钟计时，build仅一次，不能声称统计显著性。
- 调研图中的 CLOVER “RT-Cores” 标注需要修正：作者方法针对低维空间、特别是3D精确kNN，已在V100评估；它与RT-core方法比较，本身不要求RT-core。当前不优先测试它的理由是与128/200维任务不匹配。论文及作者来源在实验协议中。

## 10. 已确认独立query ANNS的完成结果（2026-09-12）

- 六组评测及图方法独立复测、用户批准的T2I CAGRA扩展均已完成。最终图 `V100/anns_confirmed/QPS_RECALL.png/.pdf`，build图 `BUILD_TIME.png/.pdf`，详细结果 `REPORT.md`，完整阈值点 `SUMMARY.md`。`PRELIMINARY_SIFT_*`仅为历史初步图。
- 每数据集1M base，独立query前1000/10000条、cosine、新GT、Recall@10，查询2次预热＋3×3平均；每份运行独立build三次，查询固定最后一次索引。此次没有完成整库self-join或NeMo Curator评测，不直接推算其端到端优势。
- 最终选择Ours原完整运行和图方法整份复测，映射见 `RUN_SELECTION.json`；不跨运行逐点挑最快。520个最终搜索点通过数据/GT、ID和计时算术检查；连同首轮共10份完整运行、879点全部保留。两次图构建参数相同不代表图内容相同。
- SIFT：CAGRA明显占优。Recall≥0.95、batch10000的最快已测点分别为Ours 443,570 QPS（0.96035）、CAGRA 1,217,076（0.95702）、GGNN 599,351（0.95354）。
- T2I：batch10000的部分中高召回区间Ours占优。同一阈值规则下Ours 230,478 QPS（0.95594）、CAGRA 134,768（0.95803）、GGNN 50,850（0.95644），约1.71/4.53倍；这是离散阈值选择，不是精确等召回。batch1000仍是CAGRA更快，不能泛化为全面领先。
- 构建均值（秒，SIFT/T2I）：Ours 360.04/368.88，CAGRA 25.46/26.30，GGNN 13.91/39.40。Ours聚类约358.16/366.19秒，是当前主要构建成本；整体build＋query是否有优势仍未证实。
- Ours已测最大Recall（B1000/B10000）：SIFT .98560/.98436，T2I .98740/.98793；没有达到.99，最多探测1024/2000簇，不作理论上限推断。CAGRA T2I扩候选池后已超过.99。GGNN T2I复测最高.98920/.98984，首轮B1000曾达.99040，不能混用两次索引或说它无法达到.99。
- GT：两数据集全部10k独立query均重算，32条FP64抽查完全一致；SIFT新旧GT一致率B1000=.9921、B10000=.99234，T2I均1.0。
- 稳定性边界：最终46/520点组间计时CV>20%，原始值全部保留。复测没有消除全部波动，短计时、共享CPU且未锁GPU时钟，接近的速度不可作显著性结论。GGNN官方GPU返回API仍含内部pinned CPU分配和事件同步，当前测的是该实现API墙钟吞吐。
- 恢复过程：首个T2I Ours进程在记录有效build前退出，原因未知，元数据标记interrupted并保留；重新运行完整成功，日志 `suite_resume.log`。初步实现与五组结果已提交并推送为 `3b40c6c`，最终结果另行提交。

## 11. LAION 独立query ANNS（2026-09-14，执行中）

- 用户明确确认LAION新方案及扩展预算，详见 `baseline/LAION_CONFIRMED.md`。image前1M建库、text前10k独立query，FP32逐行归一化、cosine、新精确GT、batch1000/10000。原始数据来源/同行配对关系/旧GT生成口径未证实，保留同编号图像，不当作self-query排除。
- 原文件均1000448×512 FP16；原GT10000×100 int64、ID最大999998。small_ground_truth_test.gt实际为500×40 int32的NPY，最大ID407274773，不用于本轮。
- 沙箱内无GPU设备；沙箱外可见8张V100。GPU0被占用，本轮选物理GPU1（UUID GPU-952b1de7-77f8-dae7-f999-e528d88879b8）。只顺序单卡评测，Ours/GGNN用TCR、CAGRA用cuvs_env。
- 新入口 `baseline/benchmark_laion.py`、`run_laion.sh`、`run_laion_suite.sh`；复用已有后端和Ours manual计时，只增加逐点保存callback。GT/规范化数据缓存放忽略目录 `.cache/anns_confirmed/LAION/`，结果独立放 `V100/anns_confirmed/LAION/`。目前仍在验证和执行中，不已有LAION性能结论。

- LAION小规模验证发现512D搜索每block请求84KiB动态共享内存，原启动器未显式opt-in默认48KiB以上额度。已加cudaFuncSetAttribute及启动错误检查，未改kernel算术/tiling；验证全簇top10与量化参考一致，最大分数差2.0862e-7。正式查询计入新增启动配置开销。失败smoke记录保留，不计入性能。

- 代码适配与512D共享内存修复已提交推送 `6873d63`。正式GT完成：FP32分块穷举10k×1M，32条FP64交叉检查top10一致率1.0；新旧GT一致率B1000=.9996、B10000=.99951。首个CAGRA正式运行在B10000/itopk1024/max_iterations1024/width1触发官方API工作区RMM内存限制，三次build及194点保留；当前在 `run_20260914_recovery/` 完整复跑并记录失败参数，不混合旧索引点。GGNN/Ours正式结果尚待完成。

### 11.1 LAION completed (2026-09-14)

- Complete selected run: `V100/anns_confirmed/LAION/run_20260914_recovery/`; validation passed for all three methods, shared normalized data/GT/source hashes, build configs, arithmetic, ID validity and timing records. Final artifacts are `LAION/QPS_RECALL_CLEAN.png`, `BUILD_TIME.png`, `SUMMARY.md`, `REPORT.md`, `VALIDATION.json`, `RUN_SELECTION.json`.
- GT: exhaustive FP32 normalized inner-product over 10k text queries × 1M image base with query tile128/base tile65536, TF32 off; 32-query FP64 top10 agreement 1.0. Legacy agreement: B1000=.99960, B10000=.99951.
- Final build means (seconds): Ours 266.027, cuVS CAGRA 24.936, GGNN 98.838. Ours stage means and all threshold points are in REPORT/SUMMARY; actual recalls are always shown and not strict equal-recall comparisons.
- Final selected run has Ours 88 points (max Recall B1000/B10000=.98550/.98722), CAGRA 267 points (max .99370/.99325; one B10000 official API workspace allocation limit recorded without QPS and recovery query valid), GGNN 185 points (max .99610/.99560). Ours did not reach .99 in this finite budget; this is coverage, not a theoretical ceiling. GGNN misses the narrow [.95,.952] neighborhood in both batches; report retains actual threshold points.
- CAGRA/GGNN/Ours timing group CV>20% points and all raw group times are retained in VALIDATION.json. GPU1 was used sequentially; source binaries, sm70 build flags, environment versions and GPU snapshots are in ENVIRONMENT.json/GPU_OBSERVATIONS.csv. No LAION data, normalized cache, GT cache or index cache is tracked.

### 12. Semantic deduplication implementation status (2026-09-14)

- 用户确认首轮先做 SIFT/T2I，暂缓 LAION；SIFT 复用 `kmeans_cache_sift.pt`，T2I 复用 `kmeans_cache.pt`。缓存均为 1M 样本、2,000 簇，维度分别为 128/200。
- 新增 `baseline/benchmark_semantic_dedup.py`：读取对应 base、归一化、复用缓存，按 NeMo 的簇内 ranked earlier-row-only 规则计算每行最大 cosine，并输出多个阈值下的删除数量、保留数量和 pairwise wall time。该脚本是缓存回放/正确性基线，不声称已完成 NeMo Curator 全流程。
- 已建立隔离路径 `/home/lwx/.venvs/nemo_curator` 并尝试安装 `nemo-curator[deduplication_cuda12]`；官方依赖解析到 Python 3.11、RAPIDS 25.10 和 PyTorch 2.14，安装在构建依赖阶段中断，环境尚未可用。没有修改 TCR 或 cuVS 环境。
- 2026-09-15 在空闲物理 GPU1 上完成脚本 smoke test：SIFT 前 2,000 条、cached clusters、batch 256、GPU V100，耗时 1.078s；阈值 0.90/0.95 分别删除 424/288 条。该结果仅验证路径和规则，不代表 1M 正式性能。
- 2026-09-15 完成 SIFT/T2I 1M 缓存回放：SIFT pairwise 3.110s，阈值 .90/.95/.98 删除 643188/287101/119505；T2I pairwise 3.022s，删除 86506/10430/925。结果与 PNG 图在 `V100/semantic_dedup/`。这仍是共同规则参考实现，不是 Ours-vs-NeMo 原生端到端结果；Ours 的 rank-aware 近似候选和 NeMo 原生依赖安装仍待完成。

### 12.1 跨数据集静态去重：实现纠正与正式测量（2026-09-30）

- 用户当前授权：T2I/LAION/SIFT 各 1M base + 原独立 query 前 10K，base 全部保留，只检测并删除 query→base 阈值匹配；暂不考虑增量去重。已有 embedding 跳过模型推理。协议 `baseline/nemo_adapter/PROTOCOL.md`。
- 隔离环境 `.venvs/nemo_curator` 已修复并跑通本任务需要的原生 KMeans setup、IdentifyDuplicatesStage、TextDuplicatesRemovalStage。NeMo package 1.3.0 / torch2.6.0+cu124 / RAPIDS25.10；启动器 `baseline/nemo_adapter/run.sh` 复用 TCR CUDA 库。文本 embedding/vLLM 和完整 Ray 多 actor 管线未验收，不能概括成所有可选功能安装成功。
- baseline 明确命名 **NeMo cross-dataset adapter**：原生 stage 创建 cuML KMeans，适配为 base-only 单进程 fit/query predict；query 所属单簇的 cross-only GEMM 为本项目实现，双方均调用原生识别与过滤阶段。结果不代表原封不动的官方 self-dedup 工作流。
- 审计发现早期 `V100/semantic_dedup_nemo/formal/` 的 SIFT fvecs 读取错误、量化分数未经精确验证、旧NeMo只调用cuML、无完整过滤写出。旧结果保留但停用于结论。新读取器以既有 ANNS 归一化数组 SHA256 校验；双方候选均用 FP32 原向量评分，GT 是全库精确 cosine top1。
- T2I 既有 top1 ID 与重算精确 cosine GT 全部一致，无需仅因 GT 重跑；本轮重测目的是修正验证和 E2E。LAION 与历史 GT 的24个不同ID对应逐元素完全相同的原始embedding，已检查全部阈值决策相同，见 `LAION_GT_TIE_AUDIT.json`。
- Ours 固定 batched+fused、K=2000、全簇top_c=2000、100候选精确验证；NeMo 单簇。当前是质量/时间配置点比较，不能直接计算等召回加速比。每方法每数据集三次 fresh 构建，物理 GPU1 严格串行；E2E 包含读取、归一化、传输、构建、搜索验证、分数写出、过滤和保留query embedding写出，排除GT/JIT/import/事后审计。
- 用户补充授权LAION阈值 .30/.40/.50/.60，仅作匹配诊断，同时保留 .90/.95/.98/.99。无正例时Recall/F1记N/A，不解读为100%质量。跨模态阈值匹配和SIFT向量去重均不等于人工确认语义重复。
- 正式评测已全部完成：6组×3次=18次运行。结果目录 `V100/semantic_dedup_nemo/validated_20260930/final_run/`，报告 `REPORT.md`，图 `E2E_TIME.png` / `DETECTION_RECALL.png`；全部阈值 `SUMMARY.csv`、两方法删除集合比较 `CONSISTENCY.csv`。原始每query分数/witness保存CSV；保留embedding仅放忽略缓存。已有未提交索引内核按SHA256记录，不随本任务隐式提交。

**三数据集当前配置结果（三次均值±样本标准差，秒）：**

| 数据集/阈值 | Ours E2E | NeMo adapter E2E | GT正例数 | Ours检测Recall | NeMo检测Recall / 删除集合Jaccard |
|---|---:|---:|---:|---:|---:|
| LAION/.40 | 57.405±0.253 | 39.212±0.677 | 428 | 1.00000 | .06698 |
| T2I/.60 | 31.133±5.112 | 16.805±0.294 | 164 | 1.00000 | .57927 |
| SIFT/.95 | 34.754±0.755 | 10.008±0.115 | 2685 | 1.00000 | .77256 |

- 全部已测阈值上，Ours每次去重决策均与GT一致；双方均无误删。NeMo在跨模态单簇配置漏检明显，LAION/.30 Recall=.09908、T2I/.50=.67002；SIFT/.85=.97086。该结论限于当前向量阈值和所测配置，不能概括为人工语义准确率或NeMo方法上限。
- Ours当前全簇配置E2E更慢，尚不能宣称端到端加速。进一步比较需在相近检测Recall下扫描预算（先确认范围）。本轮环境和batched路径不能直接替换此前TCR环境的ANN建索引对照表。
- LAION tau≥.50 与 T2I tau≥.80 全部无GT正例，Recall/F1记N/A。T2I/.70只有1个正例，不能据该点说明广泛高准确性。
- 独立正确性检查已通过，包括NeMo聚类路由对齐最近中心、簇内分块GEMM对齐masked dense oracle；120组保存的阈值输出ID/embedding逐元素核对通过，18万query分数指标复算通过。见 `CONTRACT_TEST.log` 和 `OUTPUT_AUDIT.json`。
- GPU1顺序运行且启动前空闲；无完整竞争进程监控，其他GPU有任务，主机I/O/CPU未隔离。T2I Ours三次E2E波动较大（36.905/29.317/27.177s），保留均值/标准差和原始记录，不只报最快值。

### 12.2 SemDeDup论文与评测口径复核（2026-10-02）

- 用户要求精读SemDeDup、解释此前GT与指标、重新审视公平性。本轮仅分析，未授权或启动新的性能网格。
- 复核文档 `baseline/nemo_adapter/SEMDEDUP_EVALUATION_REVIEW.md`。论文LAION实验是图像集合内部去重；下游含24常规零样本任务+6 OOD。附录A.2还抽样2000簇、扩至20近邻簇估计跨簇漏检，分母是估计值而非人工GT。
- 09-30结果严格属于query→base向量阈值存在性检测：LAION为text→image、Ours全2000簇近似top100后精确验证、NeMo单簇跨库适配。GT为FP32全库最大cosine按阈值生成的参考标签。100%表示所测阈值决策一致，不能称人工语义准确率；也不等于重复pair Recall或ANN recall@10。原数值保留，解释范围收紧。
- NeMo适配版不代表原生self-dedup流程，低跨模态Recall不能推出原生NeMo语义去重能力差。当前不同候选范围/质量的单点耗时不能给出等质量加速结论。
- 推荐待确认方案A：同一图像集合、NeMo聚类和排序，替换簇内合资格比较为Ours候选+精确验证，比较规则一致性与完整成本；方案B：各自分区/多簇方案，在匹配质量与保留比例后比较完整系统，并以训练实验验证应用收益。数据优先LAION image self-dedup；SIFT仅作系统补充。
- 源码细节：官方SemDeDup按更早样本的最大相似度一次性判定（更早者本身也可能被删），不能改成仅比较最终保留集。官方代码阈值为`>`、当前NeMo为`>=`，正式对照须固定边界。新方案尚未实施，避免将建议记录成已完成实验。

## 13. 建索引性能优化计划与实施（2026-09-19）

- 历史 LAION 1M build：Ours 266.027s，其中聚类 260.873s、量化 5.131s、重排 0.022s；CAGRA 24.936s、GGNN 98.838s。当前 `scann_indexing.py` SHA-256 与该次原始 JSON 一致。若后两阶段不变，要快于 CAGRA，聚类需降至约 19.783s，约需 13.19× 加速；这是目标预算，尚无新加速结果。
- 已核对 assignment 每轮约 4,000 次小 GEMM、N×500 损失中间矩阵，以及逐簇 2,000 次中心更新调度。具体各算子耗时占比尚未 profile，不能将代码结构推断写成测量结论。
- 首选等价优化：缓存范数/权重等不变量，分块 GEMM 后融合损失与 argmin，GPU 分组和矩统计，批量 Cholesky/solve，复用工作区并减少主机同步。借鉴 cuVS 的按 key 归约与工作区组织、ScaNN 的即时 top-1/块内聚合；不直接替换成普通或 balanced k-means。
- 需保留初始化 RNG/ID、逐行 assignment eta 与更新 `eta_tensor[0]` 的现有差异、最小 ID tie、空簇旧中心、1e-8 正则/solve fallback、停止条件，以及最终中心和标签来自相邻步骤的返回时序。批量化引起的 FP32 舍入差异需单步和完整轨迹验证，不能承诺逐位一致。
- [完整计划](baseline/INDEX_BUILD_OPTIMIZATION_PLAN.md) 包含原公式、参考源码、分阶段落地、显存/算术量估算、数值与查询质量验收，以及待确认的 profile/tile 扫描协议。单卡 V100 全量 FP32 百轮训练的计算量较大，超过 CAGRA 是目标，能否仅靠等价优化达到仍待实测。

### 13.1 第一版已实现并完成三数据集回归

- 上述段落是计划阶段记录。用户随后授权实现与测试；2026-09-19 最新验收要求：保持算法逻辑/数学等价，索引允许数值差异，最终完整建索引更快且 QPS–Recall 不退步或更好。逐位一致作为辅助证据，不是硬性验收条件。没有授权通过降低 Recall 标准接受回退。
- `scann_indexing.py` 新增 opt-in `backend='cuda_compatible'/'cuda_batched'`，默认仍为 `reference`。实现位于 `baseline/index_build_kernels/optimized.py` 与 `ops.cu`：缓存范数/权重、FP32 loss+argmin CUDA 融合、批量回传边界和错误状态；batched 额外使用分桶填充、bmm 和批量 Cholesky/solve。保持原初始化、空簇、正则/fallback、停止条件和返回时序。量化及搜索代码未修改。
- 正式入口 `baseline/benchmark_index_build.py` / `run_index_build.sh`，文档 `baseline/INDEX_BUILD_IMPLEMENTATION.md`。LAION/SIFT/T2I 各1M，GPU1/2/4分别运行，各数据集内三版本在同一卡顺序测试；每版3次fresh build＋原独立query/GT和历史全部top_c，B1000/10000、2次预热＋3×3计时。不同卡共享主机，时序和负载波动保留。
- **完整构建均值（秒，原版 / compatible / batched）：LAION 262.969 / 138.037 / 42.392；SIFT 185.217 / 109.721 / 9.457；T2I 207.369 / 100.703 / 15.370。** Batched 相对本轮原版约6.20×/19.59×/13.49×。部分原版/compatible构建方差较大，详见原始三次值；不能只对比历史慢值夸大收益。
- compatible 在三个数据集的完整可搜索状态逐位一致，所有原始参数点 Recall 一致。B1000/B10000 的 QPS 比值中位数：LAION 1.005/0.996，SIFT 1.004/1.004，T2I 1.089/1.040；个别点仍需交替复测以判断时序波动。不能以索引一致自动认定每个QPS测量点通过。
- batched 的最大逐点 Recall 降幅（绝对值）：LAION .00200、SIFT .00260、T2I .00130；SIFT B10000各点Recall提升，其他情况有升有降。部分点仍有回退，**尚未满足最终QPS–Recall不退步验收，不切换为默认版本**。下一阶段优先分析等召回曲线与数值分叉，兼容路径保留作对照。
- 历史图方法构建（CAGRA/GGNN秒）：SIFT25.462/13.913、T2I26.302/39.402、LAION24.936/98.838。Batched在SIFT/T2I低于两者历史时间；LAION低于GGNN但仍高于CAGRA。本轮未重跑图方法，不能称同场对比。
- 完整产物 `V100/index_build_optimization/20260919/`：三数据集 JSON 与日志、18 份 manual 查询 JSON、`REPORT.md`、`QUERY_COMPARISON.csv`、`VALIDATION.json`；`QPS_RECALL_CLEAN_K.png` 对比 reference/compatible/batched，`QPS_RECALL_BASELINES_K.png` 对比 batched Ours 与历史 CAGRA/GGNN，QPS 纵轴统一使用 `k` 刻度、无 faint raw points；另有带建索引数值标注的 `BUILD_TIME_BASELINES.png`，仅生成 PNG。
- 已验证27次完整构建、564个查询点的数据/源码hash、预算覆盖、ID有效性、QPS计时算术及compatible状态/Recall一致；GPU数值测试覆盖128/200/512维、空簇、tie、非默认stream、非正定solve回退和四轮轨迹；既有7项benchmark语义测试通过。
- Profile表明compatible中心更新仍有约54,503次kernel launch、1,998次Cholesky调用。独立C++调度原型 `centers.cpp` 首轮保持中心逐位一致但收益有限，尚未接入。迁移率诊断只针对batched轨迹，不代表所有轨迹都可直接复用统计。

### 13.2 增量更新实现与百万验证（2026-09-20运行，09-21归档）

- 用户要求继续优化LAION。已实现opt-in `cuda_incremental`：按迁入/迁出行更新簇统计G/v/s，只求解成员变化的非空簇；每20轮或迁移量超过1/8时完整重算。保持全中心assignment、初始化/停止条件、8bit量化及搜索；默认仍为reference。
- 代码 `baseline/index_build_kernels/incremental.py`；诊断 `baseline/diagnose_incremental_build.py`；配对runner支持 `--reference-backend cuda_batched --backends cuda_incremental`，所有缓存成本包含在fresh build内。
- GPU数值测试已通过：128/200/512维各12次更新、迁移/无迁移、空簇恢复、FP64统计核对、solve回退及公开接口四轮轨迹；结果 `V100/index_build_optimization/20260920/incremental_numerical_v2.json`（含源码hash）。最大中心绝对误差4.32e-7，既有GPU测试与7项CPU语义测试也通过。
- 用户已确认第二阶段评测方案，已在物理GPU1完成新旧各3次build、各88个查询点：旧42.548±0.589s，新32.208±0.483s（聚类26.852s、量化5.349s、重排0.007s），新/旧加速1.321×。仍比历史CAGRA慢7.272s，未完成快于CAGRA目标。
- 查询B1000/B10000的QPS比值中位数1.0000/0.9968，Recall最大降幅0.00140/0.00078。最大Recall由0.98880/0.98749变为0.98740/0.98703；B10000的Recall≥0.97最快实测点吞吐下降约3.38%（实际Recall不同）。曲线接近但不宣称严格无回退，不切默认后端。
- 独立100轮诊断：无Cholesky回退，检查点最大中心差1.61e-6，最大抽样FP64系统相对残差3.17e-7。6次build、176个query点的源码/数据hash、预算、ID及计时算术检查通过，计时组CV最高3.77%。数据检查通过与性能目标达标分开记录。
- 完整结果 `V100/index_build_optimization/20260920/LAION_incremental.json`；汇总 `LAION_INCREMENTAL_REPORT.md`；图 `LAION_INCREMENTAL_QPS_RECALL.png`、`LAION_INCREMENTAL_QPS_RECALL_BASELINES.png`、`LAION_INCREMENTAL_BUILD_TIME.png`。绘图/验证 `draw/draw_incremental_build.py`。CAGRA/GGNN仍是09-14历史结果，本轮未重跑。

### 13.3 损失缓存与量化融合（2026-09-21实现，09-22继续验证）

- 用户已确认两个独立开关的消融及组合验证。`cuda_cached`继承incremental统计更新，对未变化中心复用FP32损失列，变化列重新计算，最后仍从全部K列取argmin。新增N×K缓存，1M×2000约7.45GiB，分配包含在fresh build内。变量宽度GEMM仍可能产生浮点差异。
- `quantize_backend='fused'`使用`baseline/index_build_kernels/quantize.py`和`ops.cu`，融合128候选评分；保留原候选值、旋转/残差、floor/clamp、argmax、最终编码和scale，按当前TCR中PyTorch的sum顺序归约。小规模128/200/512维完整codes/scales/norms逐位一致，64至1024维候选评分逐位一致。未改变`gemini_quantize.py`默认实现和搜索内核。
- LAION消融已完成于GPU2：incremental / incremental+fused / cached / cached+fused完整构建三次均值为30.989 / 26.566 / 28.239 / **23.603s**。组合版聚类23.064s、量化0.532s；四种方法的最终搜索状态相对incremental均逐位一致。低于历史CAGRA24.936s约5.35%，图方法本轮未重跑，不当成严格同场速度保证。
- 消融原始数据 `V100/index_build_optimization/20260921/LAION_ablation_gpu2.json`，报告及建索引PNG在同目录。首次GPU1测量遇到其他用户进程竞争，旧版约78s；已中止本任务测量，保留`LAION_ablation.json/log`的failed/KeyboardInterrupt记录，不用于性能结论。
- `baseline/run_monitored_build.py`每5秒记录GPU/进程信息，选择空闲卡但不控制其他用户任务。百万100轮诊断`LAION_cached_diagnosis.json`已完成，7个检查点同中心全量assignment的ID均一致；原始loss误差、同标签中心误差和每轮重算列数均保留。
- 2026-09-22用户要求补齐三个数据集并输出索引时间表。沿用已确认百万规模/查询协议，在GPU2顺序运行SIFT、T2I、LAION的旧batched与cached+fused，各三次构建及全部历史query预算。当前产物目录`V100/index_build_optimization/20260922/`；完成状态以每个原始JSON的status为准。默认后端仍为reference。

### 13.4 逐样本 top-1 复用与完整损失缓存消融（2026-11-26）

- 单 V100、LAION 1M×512、K=2000、相同增量更新与融合量化。新增可选 `cuda_winner`，本次 `cluster_tile=2000`。保留上轮赢家与损失。赢家未移动的样本仅扫描变化中心，赢家失效或数值接近并列的行全扫。使用既有融合 argmin kernel。分配阶段省去完整 N×K 损失矩阵。
- 三次完整构建（含查询静态准备）均值，全重算 / 完整缓存 / 新版分别为 27.656 / 24.197 / 25.173 秒。分配阶段活跃分配峰值分别为 4.177 / 11.624 / 4.221 GiB。完整构建峰值分别为 11.965 / 12.011 / 11.965 GiB。完整缓存的峰值出现在中心更新，新版峰值出现在量化。
- 在 6 个迭代检查点，新版的全部 1M 行标签均与相同中心的穷举一致，最大绝对损失差 2.51e-6 以内。两个 batch、各三个预算返回的有序 top-10 完全一致，新版相对完整缓存的 QPS 变化为 −0.57% 至 −0.15%。当前 LAION 配置完整缓存构建最快。若要降低整个构建峰值，后续优先验证分块量化预处理。
- [实验报告、原始记录及复现说明](V100/index_build_optimization/20261126_winner/REPORT.md)。

### 13.5 Google CPU 组织方式的中心汇总 GPU 消融（2026-11-27）

- 用户要求从Google官方CPU源码分析GPU迁移挑战，随后确认LAION1M×512/K2000固定标签、FP64累加的一阶中心汇总消融。只测向量和、计数、均值，不包含分配、各向异性矩阵/求解、RaBitQ或查询。
- 源码依据是当前Google `gmm_utils.cc` 的 `SinglePassUnbalancedFloat32PartitionAssignmentAndAggregate`：数据块内按簇排序、局部累加、锁保护合并。本机ScaNN1.4.2的proto不含single-pass选项，默认UNBALANCED_FLOAT32；不能把该新版路径当成历史CPU基线实际运行路径。历史54,503次CUDA启动属于我们旧PyTorch实现，不能用来证明Google循环的代价。
- 新增隔离诊断 `baseline/centroid_aggregation/`，三种均为本项目编写的CUDA实现：逐样本原子累加、1024样本块内聚合后原子合并、全局按簇排序后分段归约。局部版使用warp协作并行，避免人为保留CPU串行执行；没有移植CPU mutex。未改生产分区代码。
- GPU0单V100，TCR，2次预热/5次正反序交替正式测量。计入排序/工作区/清零/累加/合并/均值/同步；排除读取、传输、JIT及审计。完整中位数为 **10.058 / 10.385 / 3.921 ms**，全局版相对局部版 **2.648×**。独立事件诊断：准备0.044/0.627/0.889ms，累加及合并9.834/8.926/2.677ms。临时及输出活跃峰值15.64/53.51/46.72MiB，不含共同GPU输入或内存池预留。
- 固定分配产生758,478个局部簇片段，平均1.318条/段，中位1条；全局2000簇，中位472条。逻辑坐标原子加分别512M/388.34M/0，属于程序结构推算而非DRAM/竞争硬件计数器。收益是分组粒度、线程映射、合并方式的联合效果，尚不能拆成单一原子竞争贡献。
- 12个小规模组合及15次百万输出与CPU FP64参考计数、和、均值完全一致。数据使用既有LAION归一化数组及20261022缓存原行序assignments，两者来源归一化数据SHA核对一致。原始数据/缓存未上传。
- 本轮支持“GPU需要重新选择分组范围、归约粒度和输出所有权”的架构动机；不代表官方CPU/GPU完整对比或生产各向异性中心更新的同等加速，不主张全局分组/分段归约本身的新颖性。[报告和PNG](V100/index_build_optimization/20261127_centroid_aggregation/REPORT.md)。

### 13.6 AVQ 中心更新的直接 CPU 源码对应（2026-11-27）

- 用户指出官方 `KMeansTreeNode::ApplyAvq` 比普通均值汇总更直接对应我们的批量中心更新。已复核当前官方 `scann/trees/kmeans_tree/kmeans_tree_node.h` 263–332行：接收既有datapoints_by_token，按子簇分派ParallelForWithStatus任务，叶簇成员收集为连续数组，再逐簇调用ComputeAVQPartition。不同簇可在线程池中并行；不能称为整个CPU流程串行。
- `scann/partitioning/anisotropic.cc` 的AvqAccumulator::AddVectors（26–62行）按范数权重构造二阶统计、加权向量和及总权重；GetCenter（65–76行）构造A=sI+(eta−1)G，以Eigen LDLT求解Ac=eta*v。这与本项目optimized.py中的_system/update_batched在统计量与线性系统结构上直接对应。官方利用selfadjoint rankUpdate只维护矩阵下三角；本项目bmm形成完整矩阵，不能预先宣称算术量更少。
- 我们update_batched按簇大小的2次幂桶分组并限制工作区，组内补齐且将无效行权重设0，用bmm与批量cholesky_ex/cholesky_solve处理多个簇。对应的架构动机是：将CPU线程池的单簇统计/求解任务重组为GPU上的跨簇批处理，减少逐簇算子调度并增加并行工作。属于系统执行组织优化；批量线性代数和分桶本身的新颖性需独立文献审查。
- ApplyAvq还执行中心公共rescale；本项目有1e-8正则及求解fallback、完整分配/更新迭代。因此该源码对应支持中心更新机制比较，不表示两个完整算法或数值路径相同。未核实历史ScaNN baseline启用了该可选路径，不能把历史CPU时间直接归因于它。
- 论文的批量中心更新主线应优先引用上述AVQ路径。13.5的2.648×仅是普通一阶统计的分组机制消融，作为补充证据；尚不能用它量化批量AVQ矩阵计算/求解的收益。本轮只核对源码并更新说明，未启动新性能网格。
- 架构论述修正：CPU簇间线程池并行可以合理映射为GPU多block/warp簇间并行；主机逐簇提交库算子仅是早期GPU实现选择，不是官方CPU组织方式的必然后果。update_batched保留簇间并行，用大小分桶、批量统计与批量求解组织簇间/簇内工作；不能在缺少同公式对照时宣称优于专门优化的一簇一block实现。库内部block调度未核实，不指定其映射。
- 样本分配源码补充：官方gmm_utils.cc的UnbalancedFloat32PartitionAssignment调用DenseDistanceManyToManyTop1；many_to_many_floating_point.h通过ManyToManyTop1Callback（many_to_many_common.h）对距离块求最小值并更新每条样本的当前最佳中心，已具有分块online top-1行为。我们的assign先torch.mm生成内积块，再loss_argmin以一block一样本、线程分担中心、块内归约融合各向异性损失与argmin。应区分线程并行与算子融合；后者减少损失中间结果读写，仍保留内积块，且不适用于保存完整损失的cuda_cached路径。官方普通距离分配和我们的各向异性目标不同，不能声称官方必须写出完整N×K距离矩阵。早期PyTorch的54,503次launch不能证明CPU并行机制不适合GPU。

### 13.7 分区算法选择的论文动机与相关工作（2026-11-27）

- 本轮调研、未启动性能实验。定位为“借鉴ScaNN/AVQ的score-aware目标进行各向异性IVF粗分区并适配GPU”，不能称完整官方ScaNN复现。选择依据分开描述：算法上关注高内积打分误差；系统上单分配IVF便于连续存储、多query共享，分配和更新可表达为矩阵计算/批量求解。普通/球面KMeans同样适合GPU，AVQ额外二阶统计与求解增加训练成本；现有GPU加速结果不能单独证明各向异性目标提高候选覆盖率。
- [ScaNN ICML2020](https://proceedings.mlr.press/v119/guo20h/guo20h.pdf) §3给出E_q[w(q·x)(q·(x-c))²]及球面对称查询假设下的方向权重；§3.2考虑w(t)=I(t≥T)。该理论支持高分误差代理目标，不直接保证粗分区路由召回、阈值去重完整性或人工语义正确率。compute_eta使用高维近似，训练T与去重tau应分别校准；不能把T=.1称为按tau=.95训练。单位向量有L2²=2−2IP，因此不能声称L2不适合cosine；普通KMeans中心通常非单位向量，球面KMeans每轮归一化中心，是必要对照。
- SOAR正式全称Spilling with Orthogonality-Amplified Residuals，NeurIPS2023，Google博客2024-04-10公开介绍，arXiv2404.00774。新增分配惩罚残差与主分配残差的平行分量，降低两次路由失败的相关性；与AVQ相对于原向量x的平行误差不同。它是互补的多分配设计，不能仅因实现复杂认定性能差；论文只重复压缩表示而非完整原向量，不能笼统说整体显存翻倍。我们每簇残差编码若引入SOAR，需实测新增编码/ID/去重与减少探测的净收益。
- 相关工作按层级区分，球面KMeans不是ScaNN后继：普通/球面KMeans（Faiss FAQ与Auvolat等2015），balanced/hierarchical KMeans（cuVS）；score-aware量化后续AAQ（AAAI2022，Anisotropic Additive Quantization，主要是编码层）；多分配SOAR；路由学习LTR（SIGIR2024，arXiv2404.11731）；Optimistic Query Routing（NeurIPS2025，预印本2405.12207，以簇内分数一二阶统计估计高分潜力）；图分区+模块路由（PVLDB2025，Unleashing Graph Partitioning）；CwA（arXiv2607.13728，2026预印本，联合平衡分区和神经路由，页面标注under review，勿称已录用）；更广MIPS中的Norm-Ranging LSH（NeurIPS2018）主要解决范数差异，单位向量场景该特定问题弱化。
- 建议待确认的验证：普通KMeans、球面KMeans、现有各向异性分区，固定数据/训练规模/K/初始样本/下游评分，分别使用匹配各方法的路由并补共同路由控制；比较相同实际扫描向量量下阈值pair候选覆盖、重复存在性Recall、等质量总耗时及构建成本。用FP32候选精确评分隔离分区，再接相同量化；query与base模态/分布区分，SIFT只作系统补充。SOAR后续比较需同时计重复扫描/去重和索引字节；不能仅固定nprobe声称公平。未证明覆盖收益前，论文使用“任务相关的代理目标/设计动机”措辞。

### 13.8 分区目标消融（2026-12-01）

- 用户确认先做T2I 1M，K2000，普通/球面/各向异性受控GPU实现共享实际初始中心（numpy default_rng100抽样，保存hash），100轮上限/tol1e-5/空簇保留，并统一终止后重新分配。cuVS原生balanced/hierarchical单列，100层内迭代参数、原生初始化；不能称四者同初始化或同收敛规则。
- 计划`baseline/partition_ablation/PROTOCOL.md`。每种3次fresh分区，只统计聚类/最终分配/倒排准备，不执行RaBitQ；随后同一FP16查询内核、独立query前1000/10000、cosine GT/k10、25档历史top_c、2预热+3×3。主图共同IP选簇，ordinary/balanced补L2选簇，记录候选覆盖和实际扫描量。query用每方法第0次索引；固定seed重复不构成跨seed质量证据。
- 接入`controlled.py/native.py`、`build_worker.py/query_worker.py`，后台`queue.py`、汇总`summarize.py`；结果`V100/partition_ablation/20261201_t2i_v1/`，分区数组`.cache/partition_ablation/20261201_t2i_v1/`不上传。小规模TORCH/CUVS/FAISS/QUERY检查已通过；正式完成状态查PROGRESS及每个JSON，不能将smoke当成百万结果。
- Faiss CPU 1.9.0位于`.venvs/semdedup_sift_20261111`，ordinary/spherical显式初始中心一步检查通过。TCR运行受控GPU与查询，cuvs_env26.2运行balanced。GPU0后台串行正式队列已启动。正式CPU工程比较、其他数据集、多seed、阈值去重覆盖尚未开展。
- 方法选择依据应分开：分区目标用共同查询引擎的覆盖—扫描量及QPS–Recall验证；原生CPU/GPU工程速度用另组实验。不能用官方ScaNN完整AH索引时间与单独KMeans训练时间对比，也不能把受控PyTorch均值更新时间当作最快Faiss/cuVS时间。官方ApplyAvq可选中心更新与本项目交替AVQ训练不等同。
- 同日正式首轮已完成：12次fresh分区、300个查询点、AUDIT通过。普通/球面/各向异性/cuVS balanced分区均值分别8.218/8.332/11.665/5.662秒。batch10000、Recall≥.98最快达标点QPS分别375848/451272/510549/389636，实际Recall分别.98256/.98251/.98141/.98043，扫描量68218/54794/47910/65929。各向异性对普通减少约29.8%扫描、提高约35.8%QPS，是同门槛不同实测Recall比较；.95门槛球面大batch略快，不能概括全场景最优。结论见该目录INTERPRETATION.md，曲线QPS_RECALL.png/COVERAGE_SCAN.png。GPU队列已完成。
- 同环境Faiss GPU接口也已通过一步显式初始中心检查。普通/球面重复间有FP32累加引起的分配差异，正式查询只用第0次；尚未完成多seed稳健性或原生CPU速度比较。聚类开销更大、较高召回减少扫描是本轮观察，语义阈值去重收益待验证。

## 14. GANNS baseline 落地（2026-09-24）

- 用户要求先选容易落地的baseline，暂缓PathWeaver等高适配成本方案。选择GANNS-NSW，官方源码固定`855e2cad3390acfd9c8308cb020ed5dbe69aec35`，下载至忽略目录`.cache/ganns/source/`，不上传第三方源码/数据/图。
- `baseline/ganns_adapter/`提供安装脚本、常驻GPU查询接口及正确性检查；TCR CUDA12.4、sm_70、-O3，分别编译128/200/512维。直接复用原生SearchK算法，将初始上传与最终下载从查询调用分离。官方README的e/M顺序与CLI不一致，以源码及具名接口为准。
- 在物理GPU0 V100完成SIFT/T2I/LAION各4000条base、257条独立query检查；18组batch/预算组合返回ID与官方入口全部逐位一致，重复运行一致，无非法或重复ID，9组非法预算拒绝检查通过。小规模FP64 cosine GT Recall随预算变化；不是百万规模性能结论。
- 检查产物`V100/ganns_setup/CORRECTNESS.json`及日志，详细状态/后续协议在`baseline/ganns_adapter/README.md`。官方build含CPU局部图处理及传输，完整构建计时接口仍待适配；正式1M性能扫描尚未启动，已提交具体评测口径等待用户确认。

### 14.1 GANNS-NSW百万正式评测完成（2026-09-24）

- 用户明确确认README中的正式协议，并要求继续执行。SIFT/T2I/LAION各1M，物理GPU0单卡V100顺序运行，各三次fresh build与60个独立query参数点，总计9次build、180个query点；query前1000/10000、cosine精确GT、预热2次＋3×3计时。
- 固定d_min=16/d_max=32/M_build=64/local_graph_size=2000；搜索M=32/64/128/256，e为1至256的2次幂且e≤M。没有扩展预算或调整构建质量。
- 完成常驻GPU构建接口：计入CPU局部图处理、GPU建图/合并、全部构建工作区及同步，排除初始上传/文件IO/GT/JIT。仅调整内存所有权，保持官方kernel与建图逻辑；三个维度各两次小规模build均与官方CLI的图逐位一致。原始第三方源码保持干净，适配头文件仅生成在忽略缓存目录。
- GANNS三次完整build均值±SD(s)：SIFT **2.941±0.014**、T2I **5.847±0.006**、LAION **13.520±0.002**。比历史Ours/CAGRA/GGNN均值低，但构建配置及查询质量不同，不能宣称等查询质量下构建最快。
- 当前预算最高Recall（B1000/B10000）：SIFT .98120/.98455；T2I .92220/.92275；LAION .86230/.86499。双方覆盖的报告门槛中，Ours达到门槛的最快已测QPS高于GANNS，实际Recall不完全相同，不能直接称严格等召回加速比；高Recall缺失不等于零QPS。GANNS仅测试NSW这一固定配置，不代表HNSW或其最佳调参性能。
- `V100/anns_ganns/`保存REPORT、三个原始JSON/日志、BUILD_CORRECTNESS、VALIDATION、每5秒GPU监控、BUILD_TIMES/RECALL_TARGETS.csv、QPS_RECALL.png、BUILD_TIME.png。Ours对照选09-22 cached+fused已完成数据（独立快照保存于comparison_sources）；CAGRA/GGNN为09-12/14历史，未在本轮重跑。
- 校验通过：数据/GT关联、源码与二进制hash、完整预算覆盖、返回ID、QPS算术、三次图hash一致；GPU采样未发现竞争进程，最大计时组CV为LAION约9.09%。高Recall预算扩展仍需按新范围确认。

## 15. BANG-InMemory V100 接入验证（2026-09-25）

- 用户授权先验证容易落地与小规模正确性，尚未授权新的正式性能网格。官方 BANG 固定 `c0ac04c4596a4a189c96173b881596ad00193cbe`、DiskANN 0.2 固定 `bc39cd06c0a1d668aaae9b97199d724438d617bf`；源码/生成副本/索引均放忽略目录 `.cache/bang/`。
- 新入口 `baseline/bang_adapter/setup.py`、`check.py`、`README.md`。利用 TCR CUDA12.4 编译 sm70，DiskANN 复用 cuvs_bench_env 已有 MKL，无环境升级。官方 In-memory 缺失可选 BFS 预热函数定义，生成副本禁用并拒绝此可选模式；编译期数据参数化和结果导出已完成，所有搜索设备函数逐字保持上游实现。
- GPU0 V100、SIFT/T2I/LAION 各4000 base＋257独立query，归一化FP32、FP64 cosine GT。固定R64/build L100/PQ32 bytes per vector/search L64；batch1/17/257各两次独立进程，18次检查通过：ID合法无重复、重复一致、最终top10匹配访问候选的FP64重排、候选容量有效。三个维度各一次CUDA memcheck均0 errors；未做racecheck或证明不存在数据竞争。
- 257-query Recall分别1.00000/0.95175/0.36226；LAION当前固定小配置召回偏低，原因未完全分解，需继续质量诊断。小规模结果不代表百万规模召回上限或查询吞吐。此处PQ32 bytes/vector与Ours每维8bit设置不同。
- 原始结果与报告 `V100/bang_setup/REPORT.md`、各`*_CORRECTNESS.json`、`VALIDATION.json`与日志。上游CLI自动打印的QPS不用于性能结论：包含初始传输、诊断导出且其Exclude Mem Transfers扣除了必要的内部控制同步。后续需常驻GPU查询计时接口；完整构建须注明CPU DiskANN建图/PQ＋转换＋GPU准备成本。
- 结论：三维度V100接入可行且无需重写搜索kernel；百万规模、batch10000显存以及0.85–0.99召回覆盖待验证。新性能网格和计时边界按AGENTS.md先确认。现有建索引优化未提交工作保持原状。

### 15.1 BANG-InMemory 百万正式评测完成（2026-09-25）

- 用户确认 `baseline/bang_adapter/FORMAL_PROTOCOL.md` 后，SIFT/T2I/LAION 各完成 1M base、独立 query 前1000/10000、cosine 精确 GT、单卡 V100、3 次 fresh build；查询扫描 L=16/24/32/48/64/80/96/128/160/192/224/256/320/384/448/512，预热2次＋3组×3次。
- 固定 BANG-InMemory 配置为 DiskANN R=64、build L=200、CPU16线程、PQ100 bytes/vector；构建计入 CPU DiskANN 图/PQ、中间文件、格式转换、GPU 准备与同步，输入准备、GT、编译和初始传输排除。中间文件放在 `/dev/shm`，时间包含该管线内部 IO。
- 三次构建均值±标准差（秒）：SIFT **333.327±3.406**、T2I **405.473±17.718**、LAION **955.483±69.851**。同报告中的已归档 Ours/CAGRA/GGNN 分别为 SIFT 9.554/25.462/13.913、T2I 10.663/26.302/39.402、LAION 24.180/24.936/98.838 秒。BANG 当前 CPU DiskANN+转换管线在三数据集都更慢；其 PQ100 bytes/vector 与 Ours 每维8-bit压缩格式不同，不能作等质量建图结论。
- 查询有效点：SIFT 32/32，T2I 14/32，LAION 15/32。T2I/LAION其余点触发候选容量保护，原始失败原因和参数保留，未写入伪造 QPS；最高 Recall 分别为 SIFT .99980/.99953、T2I .97160/.95305、LAION .90200/.67673（B1000/B10000）。因此 T2I/LAION 当前预算没有覆盖 .99，不能推断高 Recall 区域性能。
- 正式图表与原始记录：`V100/anns_bang/REPORT.md`、`BUILD_TIMES.csv`、`RECALL_TARGETS.csv`、`QPS_RECALL.png`、`BUILD_TIME.png`、三份 JSON 和构建日志；绘图脚本 `draw/draw_bang.py`。QPS 图使用 `recall@10`/`QPS`、k 刻度、Pareto 前沿且不显示 faint raw points。
- 常驻适配器沿用已通过三维度小规模官方结果核对和 CUDA memcheck 的二进制。正式脚本未形成完整每5秒进程采样日志，报告只承诺启动前 GPU 空闲快照，并保留该共享主机限制；后续若要严格排除短时竞争需补采样重测。

### 15.2 BANG 候选容量扩展复测（2026-09-26）

- 正式网格缺失点的直接原因是常驻适配器按上游默认 `MAX_PARENTS_PERQUERY=L+120` 分配 parent/距离缓冲区；图遍历需要更多迭代时主动返回 `Upstream candidate capacity exceeded; result rejected`。检查 GPU 空闲、`/dev/shm` 和显存后，确认这不是 V100 显存不足。上游源码注释建议不确定时使用 `2*L`。
- `baseline/bang_adapter/resident.py` 已将容量改为 `2L`，GPU kernel、L 网格和计时边界保持不变；新增 `rerun_capacity.py`，每个数据集重建一次索引，扩容构建时间单独报告，不混入正式三次 build 均值。
- T2I 扩容复测构建 721.153s，成功19/32个查询点；batch1000/10000最高 Recall 为 .99520/.99551，目标 .99 的最快点为 8,758/12,104 QPS（实际 Recall .99070/.99127）。LAION 扩容复测构建 1508.261s，成功17/32个点；最高 Recall 为 .90940/.90177，说明高 L 点已能运行，但当前固定 DiskANN 图质量仍限制召回，不能仅靠增大 parent 缓冲达到 .95–.99。
- 扩容结果与图表位于 `V100/anns_bang_capacity/`：`REPORT.md`、`QPS_RECALL_CAPACITY.png`、`RECALL_TARGETS.csv`、两个原始 JSON 和日志。原正式结果 `V100/anns_bang/` 保持不改。
- 后续若追求 LAION 更高 Recall，需要单独确认扩大图构建质量/搜索预算或继续增加容量；`2L` 在 L=512 时已达到 1024 threads 上限，继续扩容需重写终端精排 kernel 的线程组织，不能直接把常量继续加大。

### 15.3 BANG/GANNS 五方法汇总与论文口径（2026-09-26）

- 新增 `draw/draw_five_method_summary.py`，生成 `V100/anns_five_method_summary/QPS_RECALL_5METHODS.png`。图按 SIFT/T2I/LAION 的 1M base、batch=1000/10000 汇总 Ours、CAGRA、GGNN、GANNS、BANG 五条已测曲线；横轴 `recall@10`、纵轴 QPS，纵轴统一 k 刻度，只画 Pareto 前沿，不显示 faint raw points。来源路径与 SHA-256 在同目录 `SOURCES.json`，可见点校验在 `VALIDATION.json`。
- 汇总图中的 BANG 使用：SIFT 为正式结果 `V100/anns_bang/SIFT.json`；T2I/LAION 为 `V100/anns_bang_capacity/{T2I,LAION}.json` 的 `2L` 候选容量扩展复测。T2I/LAION capacity 分别覆盖 Recall 最高 .99520/.99551 与 .90940/.90177（batch=1000/10000）；原正式 JSON 中 T2I 低 Recall 点也保留，便于查看 .86–.90 区间。两轮是独立 fresh build，不混合建索引均值。
- BANG 论文 arXiv 初版发表于 2024-01，当前 v4 为 2025-04；论文摘要中的 50–400×、Recall=.9 结果是在单张 NVIDIA Ampere A100 的三个 billion-scale 数据集上报告。论文主方案把图放在主机、压缩向量放在 GPU，并利用 CPU/GPU/PCIe 异步协同；In-memory 版本用于图能放入 GPU 的中等规模数据。当前 V100 评测的是适配后的 BANG-InMemory，硬件、数据规模、PQ/图参数和计时边界都与论文 headline 不同，因此低 QPS 不能直接判定实现异常，也不能与论文数字直接等比。
- 当前 BANG 正式查询结果在 SIFT/T2I/LAION 均已测；T2I/LAION 的部分高 L 点因 `L+120` 候选容量保护失败，另有 `anns_bang_capacity/` 的 `2L` 扩容复测。SIFT 32/32 点成功，T2I 14/32，LAION 15/32；失败点保留原因，不转成零 QPS。
- 此前 BANG 单独曲线缺失的原因是 Pareto 筛选方向错误；`draw/draw_bang.py`、`draw/draw_bang_capacity.py` 已按高 Recall 到低 Recall 选择支配点再反向绘制，`draw/test_bang_frontier.py` 已验证支配关系、最高 Recall 和有效点数量。

### 15.4 BANG T2I 单索引完整容量扫描（2026-09-26）

- 用户确认在同一份 BANG graph/PQ 索引上使用 `max(L+120,2L)`，重新扫描低、中、高 L。CPU DiskANN 构建完成后，索引文件已持久化到 `V100/anns_bang_complete/index/T2I/`，包含转换后 `graph.bin`、PQ codes、pivots 和 `metadata.json`；目录约1.1GB，已加入 `.gitignore`，不上传 Git。
- 新增 `baseline/bang_adapter/complete_curve.py` 与 `scan_saved.py`。后续查询直接加载持久索引，不重复 CPU DiskANN 构建；结果写入 `V100/anns_bang_complete/T2I.json`，来源/文件哈希和失败点写入 `REPORT.md`、`INDEX_MANIFEST.json`。
- 同一 graph SHA256=`b78a2863…8695c` 用于全部搜索预算。batch=1000 的16个点全部成功，Recall=.79130–.99610；batch=10000 成功13点、失败3点，Recall=.78197–.99572。失败为 L=96/160/192 的候选容量保护，原始错误保留，没有填充零 QPS或虚构中间点。
- 五方法汇总图已改用该 T2I 单索引结果；SIFT 使用正式结果，LAION 暂用 `anns_bang_capacity`。T2I 仍有三个容量失败点，图上的连接线只表示相邻实测点，不能当作缺失点的测量值。若要让 batch=10000 每个预算都成功，需要下一步按确认范围增加容量上限或做动态容量分配。

### 15.5 BANG T2I 完整曲线补测完成（2026-09-26）

- 用户批准补测 batch=10000 的 L=96/160/192。复用同一持久化 T2I graph/PQ 索引，容量安全下限设为512；没有重新运行 CPU DiskANN 图/PQ 构建。
- 三个点全部成功：L=96 Recall=.96175/QPS=47.86k，L=160 Recall=.97803/QPS=28.43k，L=192 Recall=.98268/QPS=23.80k。补测原始记录为 `V100/anns_bang_complete/T2I_supplement_floor512.json`，索引哈希与主结果一致。
- 合并后 `V100/anns_bang_complete/T2I.json` 共32个有效点、0个失败点：batch=1000覆盖Recall=.79130–.99610，batch=10000覆盖=.78197–.99572；所有扫描预算均有实测点。绘图汇总已重新生成 `V100/anns_five_method_summary/QPS_RECALL_5METHODS.png`，T2I BANG 使用这份同一索引完整结果，横轴从.85开始。

### 15.6 BANG T2I batch=1000 完整容量扫描（2026-09-26）

- 用户澄清需要补齐 batch=1000 的整条曲线，而不是只补三个容量失败点。复用同一持久化 T2I graph/PQ 索引，使用 parent capacity=512 重新扫描全部 16 个 L（16–512）；未重复 CPU DiskANN 建图，索引文件哈希保持不变。
- 新扫描原始记录为 `V100/anns_bang_complete/T2I_supplement_floor512_b1000_all.json`。16 个点全部成功，Recall=.79130–.99610，QPS 从127.22k（L=16）降至4.45k（L=512），覆盖约0.86–0.996的完整曲线区间。
- `V100/anns_bang_complete/T2I.json` 已用这批完整 batch=1000 计时替换旧点；batch=10000 仍保留16个点，两个 batch 共32个有效点、0个失败点。五方法汇总图 `V100/anns_five_method_summary/QPS_RECALL_5METHODS.png` 已重新生成，T2I batch=1000 现显示16个 Pareto 点，batch=10000显示15个 Pareto 点；全部原始点保留在 JSON。

### 15.7 LAION BANG PQ256 高质量索引完成（2026-09-27）

- 用户授权按“同一索引、全 L 扫描、提高 PQ 质量”的流程继续评测。此前 LAION `2L` 索引没有持久化，不能直接补扫；其有效结果仍显示 PQ100/当前图最高 Recall 仅为 batch=1000/10000 的 .90940/.90177。
- 新增 `baseline/bang_adapter/laion_high_quality.py`，在本地忽略的 DiskANN 构建副本中将 PQ chunk 上限扩展到512，构建并持久化一份 LAION 1M 索引：`R=64、L_build=200、PQ256 bytes/vector、CPU16线程`，resident parent capacity floor=512（随 L 至少达到2L）。索引目录 `V100/anns_bang_high_quality/LAION_pq256_Lbuild200_R64/index/` 已加入 `.gitignore`，不上传 Git。
- PQ256 完整建索引时间为 **1069.903s**（DiskANN/native+IO 1035.028s、转换33.816s、GPU准备1.059s）。查询在同一持久化索引上扫描两个 batch 的全部16个 L，预热2次、3组×3次，32/32点成功。
- 最高 Recall：batch=1000 为 **.99000**，batch=10000 为 **.99135**；已覆盖约 .86–.99 区间。目标点最快 QPS：batch=1000 在 Recall≥.99 为 3.20k（实际 .99000），batch=10000 为 3.72k（实际 .99025）。完整原始 JSON、建图日志、建索引分解和索引哈希在对应目录。
- 图表 `QPS_RECALL_PQ256.png` 展示同一 PQ256 索引的完整曲线，`QPS_RECALL_PQ256_COMPARISON.png` 叠加历史 Ours/CAGRA/GGNN 与 PQ100/PQ256 BANG。不同 PQ 配置使用不同 fresh index，不合并为一条曲线；PQ256 的 Recall 提升伴随更高建索引时间和存储开销。

### 15.8 BANG SIFT 单索引完整曲线及五方法汇总更新（2026-09-27）

- 用户要求 LAION 汇总曲线固定使用 BANG-PQ256，并检查 SIFT 是否也需要覆盖 0.85–0.99。原 SIFT PQ100 正式结果虽然最高 Recall 达到 .99980/.99953，但最低有效 Recall 仅 .93350/.94168，缺少低 Recall 段，因此需要补测。
- 复用 SIFT 1M、独立 query、cosine 精确 GT、DiskANN `R=64/L_build=200/PQ100` 配置，重新构建并持久化一份 fresh index：`V100/anns_bang_complete/SIFT_pq100_Lbuild200_R64/index/`。单次完整构建耗时 **364.453s**（native/IO 328.923s、转换35.023s、GPU准备0.507s）。
- 同一索引使用 `max(512,L+120,2L)` 扫描 L=8/12/16/24/32/48/64/80/96/128/160/192/224/256/320/384/448/512，batch=1000/10000，共36个有效点、0失败；Recall范围分别为 .74860–.99980、.75818–.99958，已完整覆盖 0.85–0.99。L=1/2/4 的探测会产生重复 top-10 ID，原始失败保留在 `RESULT.json`，不纳入有效曲线；可复现 runner 的最低 L 固定为8。
- SIFT 完整结果为 `V100/anns_bang_complete/SIFT_pq100_Lbuild200_R64/SIFT_COMPLETE.json`，报告为同目录 `REPORT.md`。目标点最快 QPS：batch=1000 在 Recall≥.85/.90/.95/.97/.99 分别为 186.35k/158.82k/126.54k/107.91k/81.34k；batch=10000 分别为 237.22k/237.22k/162.65k/162.65k/102.77k（实际 Recall 与 L 保留在 JSON）。
- `draw/draw_five_method_summary.py` 已将 BANG 的 SIFT 曲线切换到该单索引完整结果，LAION 曲线切换到 `V100/anns_bang_high_quality/LAION_pq256_Lbuild200_R64/RESULT.json`；图例仍只显示 `BANG`，汇总图已重新生成 `V100/anns_five_method_summary/QPS_RECALL_5METHODS.png`。T2I 继续使用既有单索引完整结果。

## 14.2 GANNS 搜索预算与建图质量两阶段复测（2026-09-28）

- 用户确认两阶段方案：先固定原 `d_min=16,d_max=32,M_build=64` 图并扩大搜索预算；若最高 Recall 仍低于 .95，再提高建图质量。正式口径沿用1M base、独立 query 前1000/10000、cosine 精确 GT、预热2次＋3组×3次同步计时，建图三次 fresh build。
- 第一阶段结果位于 `V100/anns_ganns_expanded/T2I.json` 与 `LAION.json`，搜索扫描 `M=32/64/128/256/512`、`e<=M` 的1至512二次幂预算，共82点/数据集。T2I建图均值 **5.848±0.001s**，最高Recall **.95660/.95720**（batch=1000/10000）；LAION建图均值 **13.514±0.001s**，最高Recall **.90650/.90551**。相对既有正式网格的 .922/.865 上限明显提升，表明原低上限主要受搜索预算限制。
- LAION因第一阶段最高Recall低于 .95，第二阶段使用 `d_min=32,d_max=64,M_build=128`，三次建图均值 **91.116±0.500s**，结果 `V100/anns_ganns_expanded/LAION_dmin32_Mbuild128.json`。同一高质量图扫描有效 `M=64/128/256/512`（高于图度数64；`M=32`会触发上游SearchK共享内存越界，失败记录保留），70个有效点。最高Recall **.95960/.95867**；说明LAION还受建图质量影响。该配置的最高Recall点QPS仅约 **3.34k/4.23k**，体现建图质量、搜索预算与查询速度的权衡。
- 图表 `V100/anns_ganns_expanded/QPS_RECALL_EXPANDED.png` 与 `BUILD_TIME_EXPANDED.png` 仅绘制实测Pareto点、PNG格式；总报告为 `V100/anns_ganns_expanded/REPORT.md`。高质量图文件位于忽略目录 `V100/anns_ganns_expanded/index/`，不上传Git。
- 两阶段结果支持“GANNS此前的Recall上限主要受搜索与建图参数限制”的判断，不能将原 .86–.92 上限归因于算法本身；本轮尚未达到 .99，继续提高质量或预算需另行确认。适配器的高阶图边界保护、V100动态共享内存设置及复现脚本位于 `baseline/ganns_adapter/`。


### 15.9 五方法论文风格图（2026-09-28）

- 用户指出五方法汇总图中部分曲线重叠，不利于比较。保留原 `QPS_RECALL_5METHODS.png`，新增 `QPS_RECALL_5METHODS_PUBLICATION.png`：纵轴使用对数尺度，五种方法使用独立颜色、marker和线型，图例置于图顶端；仍只绘制实测Pareto点，不补造未测数据。
- 绘图脚本为 `draw/draw_five_method_publication.py`，数据来源哈希记录在 `PUBLICATION_SOURCES.json`。


## 16. 查询性能优化分析与计划（2026-10-08）

- 用户要求分析 `integration_copy.py` 和本地CAGRA源码，制定查询优化计划。计划为 `baseline/QUERY_OPTIMIZATION_PLAN.md`；尚未修改查询实现或运行新性能测试。下一阶段profile/执行参数协议待确认。
- 本地CAGRA源码存在于 `cuvs_rabitq/cpp/src/neighbors/detail/cagra/`，HEAD `52793fc83b61d52e44922b45d0e7a764ca24c657`，有已有修改；历史运行版本为 `cuvs_env` 的cuVS26.02.000，二者不能直接视为同一构建来源。
- Publication图的Ours来源是 `20260922` 三数据集 `cuda_cached_fused`；当前查询源码SHA256与三份日志相同。CPU历史分析脚本 `baseline/analyze_query_gap.py` 核验publication源文件哈希、两方法base/query哈希和QPS算术；输出 `V100/query_optimization_analysis/20261008/HISTORICAL_GAPS.json`，共30个门槛比较，无插值或新GPU测量。
- Recall≥.95最快实测点的CAGRA/Ours QPS倍率：SIFT B1000/B10000为3.56/2.22；T2I为1.55/0.50；LAION为2.94/2.85。双方实际Recall不完全一致，尤其T2I B10000为.95030/.95803；这些是历史预算门槛比较，不能称作精确等Recall的同场结果。Ours当前六条曲线均未提供≥.99点。
- 代码确定的机会：每batch对1M assignments重新bincount和ID转int32；query–cluster任务使用通用sort及多次打包；一个128线程block负责一个簇、串行处理该簇多个64query tile；D512共享内存84KiB/block；局部top-10为每query线程串行插入，再做全局topk。各项真实时间占比尚未profile。
- 优先级：P0分解profile；P1缓存索引静态元数据和工作区；P2簇×query tile并行及维度分块降低共享内存；P3任务分组/局部选择/最终合并优化；P4同卡完整回归和CAGRA复测。保持候选、评分和原搜索预算；新增静态准备成本计入build/load，query相关准备必须计查询。不能承诺全部场景超过CAGRA。
- 计时核对：原manual benchmark以“单独测量cast/pad/rotation + pipeline测量”相加得到主QPS；后续须保留该历史口径并另外用连续端到端调用校验。此轮五方法图是独立query ANNS，不等于已测全量self-join成本。


### 16.1 P0查询耗时分析完成（2026-10-08）

- 用户确认后，单卡GPU0顺序完成LAION/SIFT/T2I各1M、batch1000/10000、历史Recall≥.90/.95/.98的top_c组合，共18个分析点。固定各数据集索引；独立query、cosine精确GT、预热2次＋3×3计时。原查询源码未修改，分阶段重放的ID/分数18/18逐位一致。
- 输出 `V100/query_optimization/20261008/REPORT.md`、`STAGE_TIMES.csv`、`QUERY_STAGE_TIMES.png`、`VALIDATION.json`；三份JSON保存9次event区间和原manual/连续请求计时，压缩trace记录kernel时间、每5秒GPU日志保留。构建只为准备固定索引，不当作新三次build结果。
- 扫描阶段占比：LAION95.3–98.9%、SIFT73.2–94.4%、T2I85.4–96.7%；包含输出初始化、量化扫描和簇内top-k。最终merge约0.3–2.4%。event区间含host发射间隙，CUPTI kernel时间另外报告；没有硬件counter来证明具体访存/算力瓶颈。
- 实测更新四项优先级：先扫描kernel并发/共享内存，再静态缓存、任务整理、Top-k专题优化；局部top-k作为扫描内部分继续诊断。LAION单block84KiB shared/128线程由trace核实；只消除扫描外全部开销最多约1.01–1.05倍，无法填平历史约3倍差距。SIFT小batch静态准备约5%–7%、整理8%–12%，值得作为后续轻量优化。
- SIFT/T2I慢计时组触发7点无插桩复核，重建后的七个索引张量哈希与首轮完全一致；首轮和复测均保留，少量毫秒级波动仍需在后续优化回归时关注。GPU0采样没有其他计算进程。此轮没有查询优化收益，未重测CAGRA。
- 优化计划第7节已更新；用户仅确认并完成首轮分析，实现与参数网格尚未执行。

### 16.2 LAION 查询扫描优化与完整回归完成（2026-10-09）

- 用户仅批准LAION 1M性能验证；SIFT/T2I继续使用历史曲线，未开展新的性能测试。原版嵌入CUDA源码保持不变，默认`RABITQ_QUERY_BACKEND=reference`；原文件可从commit `b8c33ac`恢复。`integration_copy.py`仅增加可选扫描后端分派，独立实现位于`baseline/query_kernels/`。
- 三个消融后端：`scan_split`将簇内64query任务拆为独立block；`scan_d128`按128维装载、保持16维WMMA累加顺序；`scan_split_d128`组合两者。GPU任务表准备包含在查询计时中，无新增免费静态缓存；候选、量化评分、原局部top-10和最终top-k不变。
- LAION同一索引7个张量SHA256与P0一致。先24条消融，再组合版176条完整配对记录，再针对B10000胜出的仅拆分版88条完整配对记录。最终B1000固定组合版，B10000固定仅拆分版，各44个top_c，全部ID/分数/Recall一致，0无效或重复ID。72项边界/同分/非默认stream正确性测试通过，Compute Sanitizer memcheck 0 errors。
- 相对同卡配对reference，B1000加速1.352–1.568×（中位1.399×），B10000加速1.140–1.292×（中位1.252×）。Recall≥.95最快实测点：B1000从31.6k至43.3k；B10000从37.6k至48.0k。历史CAGRA分别92.9k/107.5k，仍约2.15/2.24倍；此轮没有同场重测CAGRA。原有约.987的Recall上限不变。
- 报告与完整计时：`V100/query_optimization/20261008_scan/REPORT.md`、`LAION.json`、`LAION_B10000_SPLIT.json`、`VALIDATION.json`。原源码哈希和仅行尾空格整理的对应关系保留在`SOURCE_PROVENANCE.json`及`EVALUATED_OPS.cu.gz`；已有未提交build依赖不纳入本次query提交。
- 用户要求的两图：`V100/query_optimization/20261008_scan/QPS_RECALL_BEFORE_AFTER.png`（每panel仅Original/Ours，纵轴k）；`V100/anns_five_method_summary/QPS_RECALL_5METHODS_QUERY_OPTIMIZED.png`（五方法，仅替换LAION Ours，其他历史数据保持）。原publication图不覆盖；新来源哈希见`QUERY_OPTIMIZED_SOURCES.json`。
- 后续优先：继续拆解扫描内部装载/WMMA/局部选择成本，再验证小query tile及布局，减少低密度任务空槽；局部top-k若占比明显，再实现同分规则一致的并行选择。D128单独多数变慢，不能仅凭共享内存降低判断收益。静态缓存对LAION收益有限；新配置扫描和SIFT/T2I回归仍需用户确认。

### 16.3 第二轮范围更新：加入SIFT（2026-10-09）

用户要求继续小query tile、局部top-10诊断、静态缓存的优化顺序，并新增SIFT性能回归。用户已确认具体LAION/SIFT网格，明确两个数据集分开测试、避免同一卡并发OOM，见优化计划第9节。tile16/32与显式静态context已实现，CUDA编译通过，GPU验证待空闲卡。保持reference与首轮实现，拟增加tile16/32、128线程，先诊断预算再胜出配置全历史网格。检查时8卡均有其他任务、利用率100%，新性能测量尚未启动，等待空闲卡；执行器采用正确性→memcheck→LAION→SIFT独立进程严格串行。

- 本轮推进补充：用户询问忙卡是否可用。GPU2可用显存约27GiB但利用率100%，已用于小规模非性能验证：340项正确性通过、Compute Sanitizer memcheck 0 errors；证据和源码哈希在`V100/query_optimization/20261009_tiles/shared_gpu_validation/`。6号卡曾短暂空闲后再次被其他作业占用，正式性能仍等待稳定空闲窗口。
- `queue_query_round2.py`支持在先前等待进程退出且尚无测量步骤时显式resume，并核对哈希复用上述验证；新队列等空闲卡后直接LAION→SIFT串行，遇GPU竞争停止。当前尚无第二轮正式QPS–Recall，不将忙卡验证耗时作为速度结果。


### 16.4 第二轮正式回归完成（2026-10-10）

- GPU2出现稳定空闲窗口后，LAION→SIFT独立进程严格串行完成；LAION/SIFT分别44/25个历史top_c、两种batch。索引7个张量哈希与P0完全一致，所有最终返回ID、分数、Recall一致，无无效/重复ID。340项正确性、memcheck 0 errors以及原始计时/来源/串行/GPU监测审计通过。采样峰值显存LAION约15.0GiB、SIFT约9.4GiB，监测未见GPU2其他计算进程。
- 最终固定配置及相对最初原版的全部预算QPS倍率：LAION B1000=`scan_q32_d128`＋context，1.344–2.113×（中位1.534×）；LAION B10000=`scan_split`无context，1.140–1.292×（中位1.251×）；SIFT两个batch均`scan_split`＋context，B1000为1.081–1.268×（中位1.203×），B10000为1.177–1.360×（中位1.332×）。这些范围包含Recall显示区间之外的全部历史预算。
- SIFT B1000最初tile16＋context在top_c512/768/1024回退约2%/6%/9%；结果保留在`SIFT.json`。补测同一索引、GPU2的tile64＋context完整25预算，所有点快于原版，结果为`SIFT_B1000_FALLBACK.json`。最终曲线整体选用补测配置及其配对原版，没有逐预算拼接最优实现。
- LAION小batch相对首轮tile64/D128的QPS中位再提升10.0%；top_c2000单点约低0.7%，不能宣称相对首轮逐点都更快。大batch继续保留首轮tile64/full-D，缩小tile没有胜出。默认reference与第一轮后端完整保留。
- Recall≥.95最快实测点：LAION B1000/B10000为47.0k/48.1k QPS，历史CAGRA92.9k/107.5k（约1.98×/2.23×差距）；SIFT为290.6k/735.3k，历史CAGRA895.0k/1217.1k（约3.08×/1.66×）。这是门槛比较，双方实际Recall未严格相等，未同场重测CAGRA；原Recall上限约.985–.987保持。
- 新增context约3.838MiB，准备0.54–0.61ms（SIFT补测0.536ms），计入build/load额外成本；query相关任务准备始终计入查询。本轮仅索引准备一次，没有新的三次build结论。
- 插桩诊断提示LAION小batch装载/等待约46%–50%，评分/局部top10约29%–30%；SIFT大batch评分/top10约67%–68%。这些是插桩block周期加总、含等待，不是原kernel墙钟占比；SIFT小batch诊断属于被淘汰tile16。下一步优先研究局部top10减少串行比较及LAION装载/同步优化，新变体的正式网格另行确认。
- 交付目录`V100/query_optimization/20261009_tiles/`：`REPORT.md`、`RECALL_TARGETS.csv`、`SUMMARY.json`、`VALIDATION.json`、完整原始JSON/log、GPU监测和来源哈希；两图为`QPS_RECALL_BEFORE_AFTER.png`（LAION/SIFT各两batch、每panel仅Original/Ours，k刻度）和`QPS_RECALL_5METHODS.png`（只替换LAION/SIFT Ours，T2I及CAGRA/GGNN/GANNS/BANG沿用历史）。旧图保留，无PDF，无新增搜索预算。
- 已测实现代码提交`00a2d61`；构建准备仍依赖工作区已有build改动，其源码哈希在原始结果中保留，未将这些不属于查询任务的修改隐式纳入提交。


### 16.5 第三轮查询优化启动（2026-10-10）

用户确认LAION/SIFT同卡独立进程串行，固定第二轮tile/context，验证top-10固定展开、向量化装载、组合三个开关。计时沿用预热2次＋3×3、独立query/精确cosine GT；先三个诊断预算，再完整历史top_c。新结果在`V100/query_optimization/20261010_selection/`，协议已归档。

新实现为独立`selection_v3.cu`/`selection.py`，生产reference和前两轮实现完整保留。905项同分/边界/stream/context检查通过，memcheck 0 errors。固定展开保持严格大于和已有同分优先；向量化装载保持评分和WMMA累加顺序，仅面向项目CUDA对齐分配输入。编译器资源显示展开后栈帧80→0字节，寄存器压力变化保留在`CUDA_RESOURCES.txt`。GPU6正式LAION→SIFT串行队列已启动；最终性能结论须等待完整网格，不以部分点宣布超过CAGRA。


### 16.6 第三轮查询优化完成（2026-10-10）

- 第16.5节启动的队列已完成：GPU6先LAION再SIFT，独立进程无重叠；LAION两batch各44预算、SIFT各25预算，所有最终ID/分数/Recall与reference一致。905项正确性与memcheck 0 errors，原始计时、完整预算、源码/索引哈希和GPU采样审计通过。
- 最终均为固定展开top-10＋向量化装载的组合：LAION B1000为`scan_v3_q32_d128_both`＋context，B10000为`scan_v3_q64_both`无context；SIFT两batch为`scan_v3_q64_both`＋context。原评分、候选顺序、WMMA累加精度和搜索预算保持，原版与前两轮实现保留。
- 相对第二轮配对QPS中位再提升：LAION57.9%/20.5%，SIFT42.1%/47.2%；相对最初原版中位倍率2.436×/1.509×、1.718×/1.952×。四组所有预算均比第二轮快，未逐点混合配置；范围包含图中.85以外的历史预算。LAION1组/SIFT15组触发反序复核，全部计时组合并保留。
- Recall≥.95门槛：LAION新版74.5k/57.9k vs历史CAGRA92.9k/107.5k；SIFT新版394.8k/1093.7k vs895.0k/1217.1k。实际Recall不同，baseline为历史测量，不能宣称整体超过CAGRA；LAION小batch在.98门槛稍高也不能等同严格同Recall胜出。原Recall上限保持。
- 核心证据：固定10项数组下标后编译栈帧80→0字节，资源记录在`CUDA_RESOURCES.txt`/`CUDA_RESOURCE_SUMMARY.json`；这不是实际访存计数。向量化装载仅用于项目CUDA分配的4字节对齐输入，任意未对齐storage-offset view不在实验后端支持范围内。
- context3.838MiB，本轮准备LAION1.130ms、SIFT0.656ms，仍计为build/load成本；本轮没有新的三次建索引数据。实现提交`5eae988`。
- 交付`V100/query_optimization/20261010_selection/REPORT.md`、`QPS_RECALL_BEFORE_AFTER.png`、`QPS_RECALL_5METHODS.png`、原始JSON/log、来源清单/门槛CSV/VALIDATION。旧图保留，PNG only，T2I和其他baseline沿用历史。
- 计划第11节已更新。后续优先LAION装载复用/同步，再研究候选块布局及SIFT协作评分/稳定归并；新网格需另行确认。插桩诊断含等待、不能替代无插桩墙钟成本。


### 16.7 第四轮查询优化启动（2026-10-10）

用户确认 LAION/SIFT 同卡独立进程串行，继承第三轮 tile/D/context；比较共享 query 复用＋尾部同步精简、协作评分和组合。全 D 场景跳过重复的 query 复用。先原三档预算消融再全历史 top_c，异常/回退反序复核，要求 ID/分数/Recall 一致。协议与新产物目录 `V100/query_optimization/20261010_reuse/`，独立实现 `baseline/query_kernels/reuse_v4.cu`。原版与前三轮保留、默认 reference。605项正确性通过，memcheck 0错误；98项racecheck/synccheck子集分别0竞争和0错误，LAION→SIFT串行正式队列已启动，尚无新完整性能结论。


### 16.8 第四轮完成：负结果归档，保留第三轮（2026-10-10）

- GPU6上LAION→SIFT独立进程严格串行完成各1M、两种batch的全历史预算：每batch44/25档，共276条原版/最终配对计时记录，另42条消融记录。索引七张量哈希与P0一致；所有已测候选和最终输出ID/分数/Recall一致，0无效/重复ID，监测未见同卡其他进程。
- 新候选在三档诊断相对第三轮QPS几何平均：LAION1000查询复用−15.6%、协作评分−3.5%、组合−15.6%；LAION10000协作评分−3.5%；SIFT1000/10000协作评分−4.2%/−9.1%。LAION7组/SIFT15组异常或回退反序复测，完整组保留并合并。四场景均未接纳新候选，整条曲线继续第三轮配置，未逐预算拼接。
- 第三轮配置本轮重新测量相对最初原版的累计中位倍率：LAION2.473×/1.507×、SIFT1.709×/1.974×（batch1000/10000），不能归因于第四轮新实现。≥.95门槛QPS分别74.8k/57.9k、374.7k/1080.6k；历史CAGRA92.9k/107.5k、895.0k/1217.1k，实际Recall不同，未同场重测，尚未整体胜出。
- 605项正确性与全套memcheck零错误，98项racecheck/synccheck子集零竞争/零错误；`VALIDATION.json`通过。context准备0.636/0.715ms、3.838MiB，归build/load，无新三次构建评测。原版及前三轮源码逐字保留，独立`reuse_v4.cu`保持实验状态，默认reference。
- 原始结果、消融、复核和GPU监测在`V100/query_optimization/20261010_reuse/`。两张新PNG为`QPS_RECALL_BEFORE_AFTER.png`（原版与保留配置两线、k刻度）和`QPS_RECALL_5METHODS.png`（只换LAION/SIFT本轮复测的Ours，T2I/其他baseline历史），旧图不覆盖。实现提交`1a7c7e8`已推送。
- 后续优先考虑warp内点积结果读取/评分/有序top-10，减少跨warp同步；其次D256折中布局。查询常驻shared增大到38KiB、协作评分新增barrier/写回可能导致回退，尚无硬件counter证明具体归因。后续两项为待确认的新实现/参数网格，本轮没有继续扩测。


### 16.9 第五轮查询优化启动（2026-10-10）

用户批准warp内评分/top-10与D256及组合验证。LAION/SIFT各1M、同卡独立进程串行，继承第三轮tile/context；D256只测LAION；原三档诊断预算再固定胜出配置重放全部历史top_c。计时/GT/正确性/反序复核口径不变，协议与输出目录`V100/query_optimization/20261010_warp/`。独立`baseline/query_kernels/warp_v5.cu`已实现，原版及前四轮源码保持，默认reference；726项正确性及memcheck通过，147项racecheck/synccheck零竞争/错误，正式LAION→SIFT队列已启动，尚无新完整性能结论。


### 16.10 第五轮完成：仅接纳LAION大batch的warp映射（2026-10-10）

- GPU6上LAION→SIFT独立进程严格串行：LAION30条消融＋264条完整预算记录；SIFT18＋125条。每batch覆盖44/25个历史top_c；LAION14/SIFT22组反序复核，原始组和复核组保留并合并。所有已测ID/分数/Recall逐位一致，无无效/重复ID，七个索引张量哈希与P0一致，监测未见同卡其他计算进程。
- LAION10000接纳`scan_v5_q64_warp`（full-D，无context），44预算比同场第三轮全部提升0.14%–2.11%、中位1.71%。LAION1000 warp候选中位+0.52%，但4点回退、最差−1.15%；SIFT1000中位+0.61%，6点回退、最差−3.83%；SIFT10000三档诊断最低−0.51%，未进入新候选完整网格。后三组最终保持第三轮，不逐点拼接。
- D256及组合在LAION1000三档诊断几何均值−14.18%/−13.38%，LAION10000为−4.16%/−3.39%，均不接纳。SIFT不测重复D256配置。原版及前四轮实现保留，默认reference，新后端按场景显式启用。
- 最终配置相对原版累计中位倍率LAION2.459×/1.523×、SIFT1.738×/1.968×；仅LAION10000的1.71%属于本轮新增收益。≥.95门槛QPS分别74.6k/58.9k、384.7k/1075.2k，对应历史CAGRA92.9k/107.5k、895.0k/1217.1k；实际Recall不同、baseline未重测，仍未整体胜出。
- 726项正确性与memcheck零错误，147项racecheck/synccheck零竞争/错误，新增D272尾块覆盖。`VALIDATION.json`通过。context0.549/0.598ms、3.838MiB归build/load，无新三次构建结果。插桩可能针对未最终接纳候选，不参与QPS。
- 结果目录`V100/query_optimization/20261010_warp/`保存完整原始点、消融、复核、GPU监测、来源哈希和两PNG。`QPS_RECALL_BEFORE_AFTER.png`为原版/最终两线图，`QPS_RECALL_5METHODS.png`只更新LAION/SIFT Ours；T2I和其他baseline历史，旧图不覆盖。实现提交`d9a4010`已推送。
- 后续优先研究更大候选块复用与精确等价量化码解码，见计划13.3节；尚未实现或确认新性能网格。本轮小幅增益不足以填平CAGRA差距。


### 16.11 当前接纳后端重新 profiling 完成（2026-10-11）

- 用户确认后，GPU6上LAION→SIFT独立进程串行完成1M、batch1000/10000、历史Recall≥.90/.95/.98，共12点×原版/当前版=24记录。固定索引七张量SHA与P0一致，ID/分数/Recall全部一致；不增加搜索预算、不改生产实现。当前配置仍为LAION1000 v3 q32/D128/context，LAION10000 v5 q64/full-D/no context，SIFT均v3 q64/context。
- 当前扫描event占比：LAION小/大batch90.3%–97.0%/96.5%–98.4%；SIFT75.7%–81.2%/79.4%–90.6%。9次event、连续墙钟与CUPTI纯kernel分别保存；插桩周期只描述当前接纳后端，不混入被淘汰候选，也不作为正式QPS。
- ncu入口缺少实际组件；已用nvprof12.4.127成功采集四组≥.95代表点各17项硬件指标。实际warp占用率LAION30.58%/6.25%、SIFT23.64%/24.58%；DRAM读44.4/12.2/73.1/27.5GB/s。LAION大batch84KiB shared/128线程单block驻留，执行依赖停顿64.0%；SIFT小batch同步停顿45.3%、有效矩阵比例58.6%–85.3%。四组local读写事务均0；Tensor指标为粗类别Low(1)，不可当精确百分比；stall也不是墙钟占比。Shared效率低需后续定位，不直接断言bank冲突。
- 结论：没有达到显存带宽或Tensor算力上限的证据。更新计划第14节，优先LAION大batch布局/驻留与依赖链，其次LAION小batch候选块复用、SIFT稀疏任务/同步与稳定选择，任务整理/最终merge次之。新实现/性能网格未启动，需确认。
- 完整产物`V100/query_optimization/20261011_reprofile/REPORT.md`、`QUERY_STAGE_TIMES.png`、`STAGE_TIMES.csv`、24份trace、四组counter、`HARDWARE_COUNTERS.json`、`VALIDATION.json`。生产reference/v3/v5与HEAD一致；诊断输入快照仅/tmp本地，不提交。所有原始计时、异常反序复核、索引/源码来源及GPU监测保留，正式QPS仍预热2次＋3×3且不含插桩。


### 16.12 第六轮布局优化启动（2026-10-11）

- 用户同意按profiling优先级落地，具体网格先聚焦LAION1M/batch10000。新`layout_v6.cu`按16维块排列shared operands；alias开关在跨warp保护屏障后将候选shared复用为结果缓冲。q32/D51250→48KiB，q6484→80KiB；不改变评分、累加顺序、同分处理或搜索预算。
- 366项正确性、memcheck零错误，75项racecheck/synccheck零竞争/错误。编译寄存器layout71/alias72、stack0；理论资源容量不当实际占用率或收益。原版/前五轮保留，新增显式v6分派，默认reference。
- GPU5正式LAION大batch已启动：7配置×3诊断预算，再胜出固定配置全44历史预算；异常/回退反序复核。小batch/SIFT性能不在本轮批准范围。输出`V100/query_optimization/20261011_layout/`，完整结果待归档，不以局部点宣称胜出CAGRA。


### 16.13 第六轮完成：LAION大batch显著提升（2026-10-11）

- GPU5完成LAION1M/batch10000：21条消融＋132条全44预算记录，3组消融反序复核合并保留，GPU监测未见其他同卡计算进程。索引七张量与P0一致；所有ID、分数、Recall一致，0无效/重复ID。
- 接纳`scan_v6_q32_alias`，无context；对同场上一版v5 q64，全44预算提升71.46%–99.50%，中位72.65%，0回退。范围包含.85显示区间之外的预算；对最初reference累计中位2.657×。默认reference保留，新后端显式启用，仅本轮LAION大batch性能已验证。
- 三诊断预算相对v5几何均值：旧q32=.615×，新q32 layout=.945×、alias=1.726×，新q64 layout=1.669×、alias=1.693×。布局重排与缓冲复用有消融收益；并发原因尚未用新kernel硬件counter确认，不把静态48KiB容量当实测occupancy。
- ≥.90/.95/.98最快点：原版81.8k/37.6k/14.3k，v5为128.8k/59.0k/20.6k，v6为221.5k/101.3k/35.8k；历史CAGRA218.7k/107.5k/31.3k。两侧实际Recall不同，不能宣称整体严格等Recall超过CAGRA；.95时为.95010/.95012，Ours约低5.7%。原Recall上限.98703保持。
- 366项正确性/memcheck通过，75项racecheck/synccheck零错误/竞争，最终VALIDATION通过。两图与完整数据在`V100/query_optimization/20261011_layout/`，仅LAION大batch使用本轮数据，其余panel/baseline保留历史；未覆盖旧图，PNG only。计划第15.1节已更新，实现安全提交`9f07f80`已推送。
- 下一步需确认LAION小batch/SIFT性能网格，检验布局迁移，再继续候选块复用/稀疏任务组织。当前未对其他场景自动替换代码配置，也未扩展搜索预算。


### 16.14 第七轮范围与启动（2026-10-11）

用户要求进一步验证LAION小batch、SIFT及T2I；确认具体网格时选择“先只测LAION小batch与SIFT”。T2I暂缓，本轮不启动。LAION1M/batch1000、SIFT1M/batch1000及10000，同GPU5、独立进程串行，各自固定同P0索引。原版/当前接纳版/四种v6共享布局候选，保持context设置，沿用独立query/cosine精确GT/k10、预热2次＋3×3及全部历史top_c。全预算无回退才接纳；不重测其他baseline。

原CUDA保持，复用第六轮SHA一致的安全证据，16项新增context组合正确性与memcheck通过。输出目录`V100/query_optimization/20261011_transfer/`，协议已写入，LAION→SIFT串行队列已完成，结论见16.15节。


### 16.15 第七轮完成：SIFT显著加速，LAION小batch保留现有配置（2026-10-11）

- 同一GPU5上LAION→SIFT独立进程串行完成54条消融＋282条完整预算记录；LAION44档、SIFT各25档。索引七张量及GT/输入来源与P0一致，所有被测ID/分数/Recall一致、0非法/重复ID。LAION17组/SIFT13组反序复核，全部样本合并保留，GPU监测未见同卡其他进程。
- SIFT1000接纳`scan_v6_q32_alias`＋context，全25预算相对同场v3提升37.48%–57.02%，中位**45.48%**；SIFT10000接纳`scan_v6_q64_alias`＋context，提升32.68%–88.96%，中位**71.98%**。对最初reference累计中位2.529×/3.334×，不可全部归因本轮。
- LAION1000 q32 alias候选中位+6.55%，但14档回退、最差−9.35%，分布在top_c8–64/Recall .6221–.8860，其中5点Recall≥.85；按约定整条曲线保留v3 q32/D128/context，不逐预算拼接。LAION10000沿用第六轮v6 q32 alias/no context，本轮未重测。
- ≥.95最终QPS：LAION1000 74.3k；SIFT1000/10000 570.4k/1718.4k，对应历史CAGRA92.9k/895.0k/1217.1k。SIFT大batch门槛吞吐较高，但Ours/CAGRA实际Recall为.95076/.95702，不能视为严格等Recall同场优势；.98门槛772.2k/.98160 vs795.1k/.98066，未整体超过。Recall上限不变。
- 既有v6安全证据SHA核验通过，新增16项context组合正确性/memcheck通过；context3.838MiB，准备0.562/0.522ms，单列归build/load，无新三次build结论。默认reference及所有历史kernel保留，运行配置显式选择、没有按数据集名称硬编码。
- 完整结果与两PNG在`V100/query_optimization/20261011_transfer/`，每panel来源SHA记录并审计；原版/最终图LAION大batch来自第六轮，汇总T2I和baseline历史。计划第16.1节已更新。T2I用户最新确认暂缓，尚未开展该数据集v6性能验证。


### 16.16 第八轮T2I验证恢复（2026-10-11）

用户在第七轮结束后明确要求在T2I验证最新版，恢复此前列明网格：1M、两个batch、reference/v5 q64及四个v6候选、无context、同索引、cosine精确GT/k10；三历史预算消融后胜出配置重放全25预算。默认T2I当前基线为reference，v5尚未单独接纳。GPU5串行测量，查询计时及全预算无回退规则不变，已有D256安全证据SHA复核，不重测baseline或修改CUDA。目录`V100/query_optimization/20261011_t2i/`保留完整原始数据，完成结论见16.17节。


### 16.17 第八轮完成：T2I最新版验证通过（2026-10-11）

- 同GPU5/固定同一索引，36条消融＋150条全预算记录，两个batch各25预算；4组反序复核合并保留。输入/GT及七张量索引与P0一致，所有被测ID/分数/Recall一致、0非法/重复ID，无同卡其他计算进程采样记录。
- 两个batch均接纳`scan_v6_q32_alias`、不使用context。B1000相对原版全预算2.106–2.796×（中位**2.207×**），B10000为2.098–2.887×（中位**2.721×**），全预算无回退。相对同场v5 q64对照中位1.668×/1.685×；T2I此前未接纳v5，原版倍率包含此前多轮累计优化，不能全归因本轮。
- ≥.95最快点：原版139.6k/271.7k→最终304.3k/718.9k，历史CAGRA217.6k/134.8k；Ours/CAGRA实际Recall小batch .95390/.95060、大batch .95030/.95803，不可称严格等Recall同场优势。原Recall上限.98900/.98796不变，未补造.99点。
- CUDA未修改、默认reference保留，复用SHA一致D256安全证据并审计所有真实数据输出。没有新增静态缓存或新三次build结论。原始JSON/log/GPU监测、协议、审计、报告与两PNG在`V100/query_optimization/20261011_t2i/`，计划第17.1节与kernel README的接纳配置表已更新。
- 三数据集两batch最新汇总图本轮仅替换T2I，其余Ours复用第六/七轮接纳结果，baseline均历史；逐panel文件SHA可追溯、旧图保留。下一步可研究LAION小batch低预算回退；新增kernel/profile或同场CAGRA复测范围仍须按项目规则确认。


### 16.18 当前接纳v3/v6再profiling完成（2026-10-11）

- 用户确认后GPU5完成LAION1M同P0索引：小batch77/176/512及43/64回退点，大batch79/180/512；reference/当前版及小batch43/64/176未接纳v6共19记录。19份trace、4组各17项counter，全部ID/分数/Recall一致、0非法/重复ID，输入/GT/索引/源码及GPU独占采样审计通过；6条反序复核计时合并保留。查询实现与cdeaa05保持一致。
- 当前扫描event占比小batch88.8%–96.9%、大batch94.0%–97.2%，约.95正式QPS73.9k/101.3k。大batch v6实测warp占用12.45%（历史v5 6.25%）、48KiB shared，执行依赖/同步停顿38.2%/34.1%，DRAM读21.3GB/s。支持布局提高驻留并发，未见带宽饱和证据；历史counter非同场，stall不可当墙钟占比。
- 小batch v6在c43/64回退4.48%/0.76%，c176提升7.64%；仍保留v3整条曲线。c43 v3/v6占用29.54%/12.32%，shared14/48KiB、WMMA有效比例均67.4%，支持并发/装载取舍解释，尚无单因素因果证明。L2命中率请求构成不同，不能直接排优劣。
- 计划第18节更新：先大batch寄存器预取、保持48KiB；再小batch D128的16维块布局，之后独立候选32复用；同步/评分及任务准备/merge随后。实现与新性能网格尚未启动、需确认。最终超过CAGRA仍需同场测量，当前约.95大batch距历史点还需6.1%吞吐提升。
- 产物`V100/query_optimization/20261011_layout_reprofile/`含REPORT/ANALYSIS/PROTOCOL、STAGE_TIMES.csv/PNG、全部raw JSON/trace/counter/监测及VALIDATION。context0.575ms/3.838MiB单列build/load，无新三次build结论。诊断快照仅/tmp，不上传；不替换此前完整QPS–Recall图。


### 16.19 第九轮候选预取启动（2026-10-11）

用户确认LAION1M/batch10000、GPU5、同P0索引，对比reference/v6 q32 alias/v7 q32预取，无context，三历史诊断预算再全44预算；沿用cosine精确GT/k10/预热2次＋3×3/异常反序复核，全预算无回退才接纳。独立prefetch_v7.cu保持48KiB shared，编译寄存器72→125，stack/local为0；同分和累加顺序保持。16项正确性/memcheck通过，7项racecheck/synccheck零竞争/错误。正式测量已启动，尚无新性能结论；输出`V100/query_optimization/20261011_prefetch/`，计划第19节。默认reference和历史CUDA保留，仅新增显式dispatch；其他场景不自动迁移。


### 16.20 第九轮完成：LAION大batch再提升44.99%（2026-10-11）

- GPU5完成9条消融＋132条全44预算记录，reference/v6 q32 alias/v7 q32预取，均无context。未触发异常或回退复核。索引七张量、输入/GT与P0一致，ID/分数/Recall全部一致，0非法/重复ID，无同卡其他计算进程采样。
- 接纳`scan_v7_q32_prefetch`用于LAION1M/batch10000，全44预算相对同场v6提升40.35%–46.46%、中位**44.99%**，0回退；相对最初原版中位3.870×为累计收益。默认reference及历史kernel保留，新后端显式选择，只支持D512/Q32/k10。
- ≥.90/.95/.98新版QPS323.5k/146.7k/51.2k，同场v6为221.4k/101.1k/35.8k；历史CAGRA218.7k/107.5k/31.3k。Ours/CAGRA实际Recall为.90048/.90286、.95010/.95012、.98029/.98493。.95约高于历史点36.5%，尚无同场CAGRA验证，不能称全区间严格等Recall超过；原上限.98703保持。
- 16项正确性/全套memcheck通过，7项focus racecheck/synccheck零竞争/错误。shared保持48KiB、生产寄存器72→125、stack/local0。预取与D512特化/展开整体收益已测，未独立分离贡献或复测硬件counter。无新增静态索引缓存；runner闲置context0.611ms/3.838MiB单列，无新三次build结论。
- `V100/query_optimization/20261011_prefetch/`有完整raw数据、安全/资源/来源审计、REPORT/ANALYSIS、三PNG（原版/最终、v6/候选、五方法）；汇总只更新LAION大batch Ours，其他来源SHA可追溯，旧图保留。计划19.1与kernel README已更新。
- 后续先验证现成v7在LAION小batch（含43/64），再决定是否实现D128布局；另外需要CAGRA同场重测。SIFT/T2I维度目前不受v7支持，不能直接迁移。新范围需确认，本轮未扩测。


### 16.21 第十轮完成：LAION小batch与SIFT预取验证（2026-10-11）

- 用户明确同意后，GPU5上LAION→SIFT独立进程串行完成39条消融＋282条全预算记录，LAION44档/SIFT每batch25档。索引七张量、输入/GT与P0一致；全部ID/分数/Recall一致、0非法/重复ID，GPU采样无其他同卡进程。SIFT16组反序复核全部合并保留（13波动、3未胜出q32回退），LAION0组。
- LAION1000接纳`scan_v7_q32_prefetch`＋context，相对同场v3全44档+40.54%–73.44%、中位**+62.11%**，包括43/64；原版累计中位3.967×。这里含v3 D128→v7 D512布局/全维/预取差异，不能全归因单一预取。LAION10000沿用第九轮v7/no context。
- 新增独立D128 v8：SIFT1000接纳`scan_v8_q32_prefetch`＋context，相对v6 q32中位**+5.28%**（1.99%–12.29%）；SIFT10000接纳`scan_v8_q64_prefetch`＋context，相对v6 q64中位**+11.18%**（10.64%–12.46%）。原版累计中位2.716×/3.718×。全预算无回退；大batch q32诊断0.963×未胜出，不按点拼接。
- ≥.95最终QPS：LAION1000 **122.5k**，SIFT1000/10000 **610.9k/1916.0k**；历史CAGRA92.9k/895.0k/1217.1k。实际Recall分别.95210/.95770/.95076，对方.95220/.96360/.95702，非同场严格等Recall优势；SIFT小batch仍有差距，高Recall尾部和上限问题保留。Recall上限.98740/.98670/.98553完全不变。
- 47项正确性/memcheck、20项focus racecheck/synccheck、6项实际context组合正确性/memcheck通过。v8 Q32/Q64均96寄存器、stack/local0，动态shared12/20KiB，无新硬件counter。context各3.838MiB、准备0.495/0.514ms单列，无新fresh-build结论。
- 默认reference与全部历史kernel保留，v8显式dispatch；没有按数据集名字自动路由。产物`V100/query_optimization/20261011_prefetch_transfer/`含REPORT/ANALYSIS/VALIDATION、三PNG、完整raw与来源SHA；五方法图保留第九轮LAION大batch、第八轮T2I及历史baseline。计划第20节和kernel README接纳表已更新。
- 下一步建议CAGRA同场复测及SIFT小batch新版profiling，范围另行确认；当前批准的三个场景验证已完成，本轮未扩T2I。

### 16.22 SIFT最新版v8小batch profiling完成（2026-10-11）

用户确认后GPU5固定P0索引，SIFT1M/batch1000/c20/40/80，原版/v6 q32/v8 q32共9条计时及trace、4组17项counter。ID/分数/Recall一致，GT/索引/来源审计通过、无同卡其他进程采样。v8扫描event占63.3%–71.8%，routing .287–.298ms；评分/top10/等待占插桩周期61%–63%，同步发射停顿55.6%–64.7%，warp占用28.9%–30.0%。插桩周期/stall不当墙钟归因。context .592ms/3.838MiB单列，无新构建结论或baseline复测。

产物`V100/query_optimization/20261011_sift_reprofile/`含完整计时/trace/counter及阶段PNG、REPORT/ANALYSIS/VALIDATION。下一步优先q32两warp/64线程单因素迁移，再任务整理融合，再top10；优化收益待测。用户已明确同意下一阶段SIFT小batch原版/v8/v9 64线程，三诊断预算后全25历史预算，原计时和结果一致规则不变。尚未接纳新kernel。

### 16.23 SIFT小batch 64线程优化接纳（2026-10-11）

用户确认后GPU5完成9消融＋75全预算记录，固定P0索引/cosine精确GT、原计时，15组反序复核合并保留。接纳`scan_v9_q32_t64`＋context，25档相对同场v8 q32中位**+7.12%**，范围+2.71%–12.00%，0回退；原版累计中位2.906×。约Recall .906/.9577/.9806的QPS **722.7k/645.0k/510.3k**（v8为696.5k/610.1k/476.4k）。全部ID/分数/Recall一致，0非法/重复ID，Recall上限.98670不变。SIFT小batch仍低于历史CAGRA，未宣称完成超过目标。

新增独立twowarp_v9.cu：q32/D128改为64线程，两warp分担装载与计算，shared12KiB、生产124寄存器、stack/local0。默认reference及所有历史kernel保留；其他数据集/batch配置不变。context .548ms/3.838MiB单列，无新build结论或硬件counter。16项正确性/memcheck、7项racecheck/synccheck、2项context集成/memcheck通过；源码/输入/GT/索引/计时/绘图来源审计通过，无同卡其他进程采样。

首轮诊断计数器循环边界经代码复核修正，初始版本与原始结果标记superseded存于`V100/query_optimization/20261011_sift_twowarp_precheck_archive/`，不用于最终结论。修正后全套安全与性能重跑，正式结果及三PNG在`V100/query_optimization/20261011_sift_twowarp/`。计划21.1与README更新，五方法图仅更新SIFT小batch，其他最新接纳结果与历史baseline保留。下一步优先任务整理融合，尚未实现，性能网格需另行确认。


### 16.24 SIFT小batch任务准备融合接纳（2026-10-11）

用户确认后GPU5完成9消融＋75全预算记录（25档），17组反序复核全部合并保留。固定同P0索引/cosine GT，ID/分数/Recall一致、0非法/重复ID；所有工作区分配计入查询，context .627ms/3.838MiB单列。接纳v9＋histogram路由＋context：相对同场v9旧路由全预算**+4.04%–34.50%，中位+19.73%**、0回退；对最初原版累计中位3.348×。约Recall .906/.9577/.9806为**892.9k/795.0k/588.6k QPS**，上限.98670不变。历史CAGRA实际Recall更高且未同场复测，尚不能宣称整体超过。

`routing.cu`三个CUDA kernel计数/前缀和/分发取代排序与张量整理；原子分发可能重排同簇query，但每query簇rank、候选遍历及tie保持，扫描CUDA不变。28项覆盖/边界/tie/context/stream正确性与memcheck、7项racecheck/synccheck通过；源码/索引/GT/计时/绘图审计通过，GPU采样无其他计算进程。

运行设置`RABITQ_QUERY_BACKEND=scan_v9_q32_t64`、`RABITQ_QUERY_ROUTING=histogram`＋既有context；JSON的`scan_v9_q32_t64_histogram`为组合标签。默认reference和历史代码保留；新路由k10/最多2048簇，仅SIFT1M/batch1000正式验证，其他场景不自动迁移。结果与三PNG在`V100/query_optimization/20261011_sift_routing/`，计划第22节与README更新。后续建议先确认SIFT大batch/LAION迁移网格，再定点诊断扫描/top10；无新build结论或CAGRA复测。


### 16.25 任务准备融合迁移准备（2026-10-11）

用户要求扩展到SIFT1M/batch10000、LAION/T2I1M两batch。新增迁移测试63项正确性/memcheck，17项focus racecheck/synccheck全部通过；D128/256/512、空簇/同分/context/stream及10000×1024路由覆盖，CUDA与routing代码未修改。runner/绘图/审计已准备，拟保持各场景原backend/context、三历史诊断预算及全25/44预算、同GPU独立进程串行；用户已明确同意该具体网格（“同意，按此范围串行验证”），GPU5已完成SIFT→LAION→T2I串行正式测量，结论见16.26节。产物`V100/query_optimization/20261011_routing_transfer/`，协议与安全证据已保存。执行入口`baseline/run_query_round13.sh 5`；不能仅凭测试通过接纳性能。


### 16.26 任务准备融合三数据集迁移完成（2026-10-11）

用户确认后同GPU5独立进程串行完成45消融＋489全预算记录，SIFT大batch25档、LAION两batch各44档、T2I各25档；3组反序复核（LAION1/T2I2）合并保留。全预算0回退，五场景均接纳histogram路由。相对同场现有版中位提升：**SIFT10000 +4.73%，LAION1000 +4.41%/10000 +1.23%，T2I1000 +7.08%/10000 +2.26%**；SIFT小batch沿用第十二轮。扫描backend/context不变，两个环境变量默认仍reference，显式启用`RABITQ_QUERY_ROUTING=histogram`，结果标签后缀非扫描backend名。

所有ID/分数/Recall一致、0非法/重复ID，七张量P0索引/GT/来源和GPU独占采样审计通过。63迁移正确性/memcheck、17 racecheck/synccheck通过；本轮没有改动扫描或routing源码。所有临时分配计入查询，context各3.838MiB，准备SIFT/LAION/T2I .539/.646/.559ms单列；无新build结论。

约≥.95 QPS：SIFT大2020.2k、LAION小/大126.9k/148.5k、T2I小/大333.5k/729.4k。baseline历史未同场重测，实际Recall不同；LAION大batch本轮+1.23%为有限收益，不作跨硬件保证。Recall上限保持。完整raw、三PNG、REPORT/ANALYSIS/VALIDATION在`V100/query_optimization/20261011_routing_transfer/`，五方法图仅SIFT小batch沿用第十二轮，其余Ours本轮。计划23.1与README接纳表更新；下一步建议最新版扫描/top10/最终merge定点profiling和CAGRA同场比较，范围需确认。


### 16.27 阶段结束与组会汇报口径（2026-10-11）

用户明确“目前就先优化到这”，本阶段停止继续优化/评测，转为总结。汇报围绕profiling→扫描低并发/装载依赖与同步/局部top10/任务整理→对应CUDA实现。主要收益来自query任务拆分、16维块共享布局及缓冲复用、top10固定展开与打包装载、候选寄存器预取；静态context、SIFT两warp和histogram路由作为后续补强。原版已使用WMMA/Tensor Core，不把新增Tensor Core当作本轮创新；D128维度分块为探索阶段方案，最终接纳扫描按完整维度运行。历史每轮增益相对各自同场上一版，组合实验不能拆成独立贡献或直接把百分比相加。

最终总体口径：三数据集显著缩小与历史CAGRA的差距，若干场景/Recall区间更快；SIFT小batch及高Recall尾部仍有差距，baseline未同场复测。Original指查询优化P0固定索引上的原查询后端，累计收益不包含重新改变索引。主要实现入口`integration_copy.py:337`，独立CUDA位于`baseline/query_kernels/`，原版保留、显式开关启用。


## 17. 固定历史库增量阈值去重（2026-10-22，规则验证与校准中）

- 用户已确认以现有base为S、独立query为Q；LAION图像→历史、文本→新增，T2I同原跨模态任务，SIFT为向量系统补充。LAION query文件实际1,000,448×512 FP16，旧ANNS只用了前10K；本轮只测试去重后batch100/1000/10000，不全量跑百万query。用户同意SIFT仅100/1000（独立query共10K，2K留作校准）。
- 用户确认开始落地规则验证和独立校准；正式扫描须在校准报告后确认tau及pairwise_batch_size。完整协议 `baseline/incremental_dedup/PROTOCOL.md`，新产物 `V100/semantic_dedup_incremental/20261022_calibration_v1/`，原始向量和庞大中间文件仅在忽略缓存。
- 固定S1M且不插入保留Q；先按原ID升序精确贪心批内去重，最终Q两两低于tau；参考为每条query与完整S的FP32分块穷举，关闭TF32，距tau<=1e-4的query完整S FP64复核。重复召回按删除决策，精确率门槛99.9%，不是ANN Recall@10。
- NeMo必须每批官方S+Q聚类/历史优先metadata排序/官方pairwise/阈值识别，只取Q删除标记。Ours一次建索引复用，target_k10、top_c1/2/4/8/16/32/64、最新版显式backend+histogram；原始FP32候选复算。起点主存已准备Q，终点主存完整标记，build/load/context单列。
- 本阶段选择空闲物理GPU0串行。9项基础规则验证通过。官方NeMo首次因Ray临时socket路径过长失败，短路径修正后暴露缺少dask（raft-dask的分布式依赖）；两次失败记录保留，尚未宣称完整官方流程跑通。
- LAION校准实测：独立10K query，tau .30/.35/.40/.45/.50批内去重后分别144/251/442/732/1177条，正例139/125/23/2/0。跨模态阈值与文本批内相似度导致大量剔除；尚不能保证测试池能凑出1000/10000实际batch，也不能用提高tau后零正例的配置声称高质量速度。其余校准与工作流验证继续，结论以最终报告为准。

### 17.1 第一阶段已完成部分与环境阻塞（2026-10-22）

- 三数据集独立校准完成，均穷举完整1M S，未物化测试向量或生成测试标签（只为文件版本哈希读取原文件字节）。T2I tau .50/.55/.60/.65/.70批内去重后2375/3522/4888/6166/7422条，正例1917/993/132/6/1；SIFT tau .90/.95/.98保留1774/1968/1996条，正例1306/514/140。
- 9项基础规则通过；Ours batch100三维度×7个top_c共21组ID/量化分数/删除标记与reference完全一致，非法候选先掩码验证通过。仅2048条合成S，不能外推1M性能。独立CPU FP64审计13组阈值的保留集合两两<tau和所有批内删除witness>=tau全部通过。
- 新REPORT、CALIBRATION_SUMMARY、逐query参考/标签CSV、ID、批内删除证据、源码SHA及GPU采样保存在新运行目录。建议讨论T2I .55、SIFT .95；LAION .35或.40的样本量/正例取舍尚待确认，不保证测试候选池能填满大batch。不得用零正例配置作质量速度结论。
- 官方完整NeMo流程因缺少Dask/UCX依赖停在Ray/RAFT创建阶段。已只读解析18个缺失包的锁定清单，排除重复CUDA工具包；实际安装被自动审批拒绝，原因是既有校准授权不覆盖对现有venv的持久环境变更。已请求用户明确批准，ENVIRONMENT_AUDIT确认现有环境完全未改。继续执行不受影响的校准和Ours验证后，官方流程/pairwise batch校准及正式速度扫描仍未完成，不能声称获得两方速度比较。

### 17.2 用户批准最小环境修复并恢复官方流程（2026-10-22）

- 用户明确批准“允许仅补齐这18个缺失依赖”。按MISSING_REQUIREMENTS精确版本安装Dask/Distributed2025.9.1、dask-cuda25.10、UCXX0.46等18个缺失包，排除重复CUDA；ENVIRONMENT_REPAIR确认所有原有包版本不变，五个官方semantic源码SHA亦不变。之前拒绝及未变环境审计保留为历史状态。
- 完整workflow接入采用官方RayClient维持1 GPU/8 CPU专用head，解决原executor每阶段shutdown导致后继阶段回到默认资源的问题；使用全新路径和官方目录初始化。未改聚类、排序、pairwise或阈值代码。native_smoke_v3失败为输出目录未初始化，原日志保留；v4继续验证。
- 下一步独立参数校准：完整1M S，LAION暂用.35/Q100、T2I .55/Q1000、SIFT .95/Q1000，仅取独立校准Q；K2000官方workflow后，从官方簇按大小16个等分位点选择代表簇，以原生PairwiseCosineSimilarityStage.process比较batch512/1024/2048/4096、2预热+5次。阶段计时含读/排序/计算/写出，不是正式完整请求速度；正式tau和batch仍待最终确认。

### 17.3 官方流程与参数校准完成（2026-10-22）

- native_smoke_v4完整官方workflow通过单/多簇、历史优先、历史不删除、阈值等号及逐簇FP64审计；最大得分误差9.8e-8。18个新增依赖之外原包版本不变，官方源码未改。之前失败记录保留，环境阻塞已解除。
- 完整1M S/K2000校准：LAION .35/Q100为TP0 FP0 FN60 TN40，T2I .55/Q1000为171/0/105/724，SIFT .95/Q1000为187/0/58/755。所有Q ID恰出现一次，witness原向量FP64复算及标记提取通过。LAION零召回不是漏读Q；不能据单配置推断整条曲线。
- 16代表簇的原生pairwise四档、2预热+5次完成，最低中位数建议LAION1024/T2I4096/SIFT1024。T2I4096比1024仅低约.025%，IQR重叠，不宣称确定优势。该阶段时间不是完整请求时间，不能计算双方加速比。续报NATIVE_REPORT及原始CSV/JSON已存。

### 17.4 正式参数获确认并启动（2026-10-22）

- 用户明确回复“采用上述配置”：锁定LAION tau=.35/pairwise1024，T2I .55/4096，SIFT .95/1024，精确率门槛.999及原搜索网格。批准对不足batch如实记样本不足，不改tau/复制填充。正式目录`V100/semantic_dedup_incremental/20261022_formal_v1/`及LOCK.json。
- 独立测试准备完成：LAION全部990448候选去重后1739，100/1000正例53/481，10000不可用；T2I检查43669条保留10000，三档正例32/261/2638；SIFT检查1018条保留1000，两档正例34/215。所有删除witness和保留样本对均FP64核验，完整1M S参考和32条FP64抽查通过。
- 正式测量即将串行执行，不提前声称速度结论。每次NeMo全新计算，保存Q分数/标记/计数/时间后仅清理当次新生成的中间parquet，保留历史及校准文件。Ours初建及缓存重载/静态context分别计费，各正式batch/top_c与reference做正确性核对。正式主样本2预热+5次，阶段诊断另测。

### 17.5 正式测量运行状态与自动收尾（2026-10-22）

- LAION Ours两batch×7 top_c共14配置、98次含预热运行已完成；与reference的ID/量化分数/删除标记完全一致，落盘CSV独立复算指标通过。95%目标最快点：Q100/c16为1.938ms、Recall51/53=.962264；Q1000/c64为5.472ms、Recall463/481=.962578；实测precision均1。两档99%未达到。不是与NeMo等质量的加速结论。
- NeMo正在逐批官方重算；首个LAION Q100/K500的5次正式中位数77.099s、Recall0、precision N/A。完整网格共84配置（Ours49/NeMo35）、420次正式+168次预热，预计耗时数小时，必须完整保留低质量结果。
- `PROGRESS.md/json`每30秒更新；`finish_formal.py`等待队列成功结束后自动逐次审计标记并生成REPORT、TIME_RECALL/QPS_RECALL两个PNG、全部配置/目标/初始及累计成本表。失败时保留状态，不生成成功结论。
- `sync_finished.py`仅在最终审计通过后更新本记忆并提交/推送本次运行产物；遇到其他暂存工作、记忆文件改动、分支/远程变化或非预期文件则停止同步并保留现场，不带入他人修改。同步状态位于忽略缓存同run下GIT_SYNC.json。测量/绘图/Git同步状态分别记录，不能把“正在运行”当作完成。

### 17.5.1 Ours 空闲卡并行验证完成（2026-10-22）

- 用户明确允许Ours换空闲卡并行验证。确认GPU1（V100-SXM2-32GB）空闲后，以相同锁定参数、只读共享测试Q/参考标签和独立索引缓存完成T2I 21配置、SIFT 14配置，共245次含预热运行，总墙钟45.743秒。全部配置的优化实现与reference ID/分数/删除标记一致，所有落盘标记独立审计通过，实测删除精确率均1；召回仍按各配置实际值报告。
- 结果在`V100/semantic_dedup_incremental/20261022_ours_parallel_v1/`，含原始时间、标记、哈希、AUDIT、目标表及Ours QPS–重复召回率PNG。95%目标最快实测点：T2I Q100/1000/10000为1.673/2.899/8.701ms，SIFT Q100/1000为1.055/1.464ms；实际召回见REPORT。加上此前LAION，Ours三个数据集均已完成验证。
- 主实验GPU0队列保持运行，T2I/SIFT正式同卡计时仍按原队列执行；GPU1结果单独保存，不与GPU0 NeMo直接计算加速比。主PROGRESS只统计GPU0正式队列。并行期间CPU/文件系统共享，起止时间已记入主PROVENANCE，最终报告将披露；不得把辅助验证完成当作整项比较完成。

### 17.5.2 中断核验、原协议恢复与三数据集预览（2026-10-23）

- 用户询问完成状态时发现原队列及监控进程均已不存在，GPU0空闲；最后日志为10月22日16:11（北京时间），旧PROGRESS的running为过期状态。中断原因未知，日志未记录正常结束，不能继续宣称后台一直运行。NeMo已完成LAION10/10配置、T2I1/15完整配置，SIFT0/10；T2I第二配置有不完整重复记录。整体完整配置46/84，尚无最终报告或审计。
- LAION NeMo全部10配置已完成：Q100五档召回均0；Q1000仅K8000找到1/481个正例，召回.002079，其他四档0。无误删，零删除配置precision N/A；不能据此计算95%目标等质量加速比。Ours主GPU0的LAION14配置、T2I21配置完成，SIFT辅助GPU1已有14配置。
- 已在确认空闲的同一GPU0恢复原网格。新增独立后台监督器及NeMo恢复入口；完整配置逐字保留，不完整配置/旧GPU日志移入`20261023_recovery_v1/`，使用新工作目录重新执行2预热+5次，不复用旧最终答案。恢复初始化成本与源码版本单列；算法文件哈希与中断前一致。临时夹具验证完整配置文件哈希不变、不完整输出归档、仅缺失配置重测及启动费用分离均通过。完成后仍执行全部标记审计、绘图和受限Git同步。
- 原`20261022_ours_parallel_v1/OURS_QPS_RECALL.png`只含GPU1补跑T2I/SIFT，未包含此前GPU0的LAION，数据未丢失。新增`20261023_ours_overview_v1/OURS_QPS_RECALL_ALL.png`含三数据集，明确LAION/T2I来自正式GPU0、SIFT来自辅助GPU1；49配置343次标记复算通过，源文件路径与SHA已记录。原图保留；混合卡预览不代替双方同卡主图。LAION10000仍因去重后1739条而缺失。

### 17.5.3 后台运行与断联检查（2026-10-23）

- 用户要求类似nohup的后台运行以避免SSH断联影响。只读确认当前监督器PID1092405的PPID=1、SID=PGID=1092405、TTY为空，stdin为/dev/null，stdout/stderr均指向缓存recovery_supervisor.log；已独立运行，未中断重启。恢复后的T2I NeMo已完成2/15配置，证明前次聊天结束后仍在推进。
- 新增`baseline/incremental_dedup/start_formal_background.sh`，使用nohup+setsid、三流脱离终端、独立日志与PID文件；检查运行锁防止重复启动，启动前确认原GPU0空闲及LOCK授权。已有任务时只返回状态。普通SSH断联通常不影响该进程，但不能抵御服务器重启、OOM/SIGKILL或系统清理整个用户/作业组；上次中断原因仍未确定。


### 17.6 正式增量去重网格完成（20261022_formal_v1）

- 同一GPU0串行完成84个配置、588次含预热运行；全部落盘Q删除标记已独立重算TP/FP/FN/TN，官方Q覆盖及得分审计、Ours reference一致性检查通过。
- 完整报告、两张PNG、配置/IQR/目标质量表、初始及累计成本在`V100/semantic_dedup_incremental/20261022_formal_v1/`。阈值与参数均按LOCK冻结，90/95/99%只从满足精确率门槛的实测配置选择，未达到则注明，不外推。
- LAION10000样本不足；LAION/T2I仍为用户确认的跨模态向量阈值匹配。累计成本是初始准备加1至5次固定Q重算，不声称测过不同到达批次。具体质量/速度以REPORT和TARGETS为准，不能把不等质量点直接称为加速比。

### 17.7 原始 Q→固定 S 的 Ours 重评测完成（2026-10-24）

- 用户明确每条Q仅与固定S查重、Q1不参与Q2判定，并要求先重跑Ours三数据集。取消批内去重，沿用校准隔离后的原始query ID升序前缀；保留Q内重复内容、S保持1M且不插入Q。新协议`baseline/incremental_dedup/CROSS_SET_PROTOCOL.md`，不改历史结果及NeMo。
- 只读复核完整独立校准原始Q：LAION .35为5474/10000=54.74%，T2I .55为1993/10000=19.93%，SIFT .95为543/2000=27.15%。三组有充足正负例，保留此前阈值，固定本轮工作点；不根据新测试性能挑tau，不宣称人工语义重复阈值。正例=按完整S精确参考应删除的query，负例=应保留的query，正例比例描述输入组成。
- GPU0通过nohup/独立会话串行完成56配置、392次含预热运行（280正式）。LAION/T2I实际Q100/1000/10000，SIFT100/1000；target_k10、top_c1/2/4/8/16/32/64及接纳的backend/histogram/context不变。核心构建/查询文件SHA与旧轮一致，新增测量PID用于同卡进程采样审计。
- 完整S精确标签、阈值附近FP64和32条抽查通过；所有batch/top_c优化与reference的ID/分数/标记一致，全部落盘Q标记重算指标通过，GPU采样未见同卡其他进程。实际正例：LAION55/557/5549，T2I28/214/1929，SIFT34/227。实测precision均1。
- 95%目标最快配置：LAION Q100/1000/10000 top_c32/64/64，2.207/5.243/31.129ms，实际Recall .963636/.962298/.970625；T2I c8/8/16，1.647/2.888/8.673ms，Recall .964286/.967290/.977190；SIFT c8/8，.972/1.487ms，Recall .970588/.964758。LAION三档99%未达到，T2I/SIFT均有99%达标配置。新旧Q分布不同，不将两版曲线差异归因为代码加速。
- 结果`V100/semantic_dedup_incremental/20261024_cross_set_ours_v1/`含新QPS/TIME PNG、完整原始结果/标记/标签、阈值复核、环境源码、目标质量表和初始/累计成本。SIFT10000因独立测试池8000而未安排；LAION10000已完整测量。批内重复保留/ID不变/校准隔离/大小边界夹具通过；大向量和索引只在忽略缓存。

### 17.8 SIFT 全部 10000 条 query 补测完成（2026-10-24）

- 用户明确要求SIFT直接使用全部10000条query，不为此批预留校准集。固定tau=.95，使用原文件ID 0..9999各一次，Q内重复保留，S仍为1M。包含此前校准的2000条，记录重叠且没有根据本轮测试重新选择阈值；100/1000旧结果保留。
- 原空闲GPU0通过nohup独立会话完成7个top_c配置、49次含预热运行（35正式），准备/参考/测量/合并审计绘图总墙钟32.617秒。大batch沿用已接纳scan_v8_q64_prefetch+histogram+context，target_k10，主存Q到主存标记的完整计时不变。
- 全部10000条原文件归一化向量与ID逐项核对；完整S精确参考正例2685（26.85%），阈值附近FP64及32条抽查通过；此前1000条共同ID参考判定一致。优化与reference的ID/分数/标记一致，七档删除精确率均1，采样同卡进程审计通过。
- 90/95/99%目标最快实测top_c为4/8/32，实际Recall .919181/.965736/.997765，中位耗时3.679/4.047/6.672ms，QPS约271.78/247.09/149.87万。所有七档原始时间、标记、参考、环境和哈希均保存。
- 新目录`V100/semantic_dedup_incremental/20261024_sift_full10k_v1/`的QPS_RECALL.png/TIME_RECALL.png已补齐SIFT10000面板，其他56个配置引用此前原始Q运行，不重复测量。合并63配置441次标记重新审计通过，REPORT_SOURCES记录来源；旧图和数据不变，未重测NeMo。
- 同日按用户要求，将该目录QPS_RECALL.png纵轴改为以10为底的对数刻度，主刻度显示10的整数次幂；原线性图备份为QPS_RECALL_LINEAR.png。仅从既有结果重绘，原始测量和TIME_RECALL.png不变。

### 17.9 官方 NeMo 单簇候选覆盖率诊断完成（2026-10-24）

- 用户明确批准实施单簇覆盖率诊断。三数据集S各1M、Q各10000：LAION/T2I沿用原始Q评测ID，SIFT全部原query；tau固定.35/.55/.95。通过现有NeMo 1.3.0原始KMeans阶段对S∪Q聚类，K=500/1000/2000/4000/8000，每配置一次，沿用seed100/max_iter300/tol1e-4/k-means||/n_init1/全量fit。GPU0后台串行完成15配置，诊断墙钟1359.485秒；不作QPS比较。
- 覆盖率定义：完整S参考正例中，所在簇的全部S里存在任意达标样本的比例。全库top1跨簇时仍穷举同簇其他S，避免用top1标签近似；原始归一化FP32、关闭TF32、阈值附近FP64。分区ID全部恰一次，合成规则与官方pairwise函数核对、32条/配置CPU FP64穷举抽查及全部落盘S/Q witness CPU FP64复算通过；15万query记录独立审计通过。
- 按K递增的覆盖率：LAION **0/0/0/0/0%**（正例5549）；T2I **40.69/41.94/33.02/25.56/22.40%**（正例1929）；SIFT **81.94/78.99/78.36/77.84/76.24%**（正例2685）。本次分区下均未达90%。LAION多数正例进入无历史S的簇，例如K1000/4000/8000全部5549个正例均如此；反映该联合分簇对现有文本Q/图片S任务的候选范围问题。
- 另精确比较同簇较早Q，推演潜在Q-Q误删数量：LAION每档4292–4384、T2I5709–5965、SIFT19–29。该项是原始向量上的规则诊断，未运行完整官方pairwise，不作为官方端到端实测质量。全库top1在簇外但另有S达标的案例已单列，例如T2I K1000有111条。
- 结论仅适用于这15个单次官方S∪Q分区；不是NeMo所有配置的理论上限，不能当作S-only静态适配版结果。仅去掉Q-Q能纠正该类误删，簇外漏检仍需调整候选生成；建议先验证S-only分区与必要的多簇搜索覆盖率，再投入正式速度比较，尚未执行这些新变体。
- 结果`V100/semantic_dedup_incremental/20261024_cluster_coverage_v1/`含REPORT、SUMMARY、CLUSTER_COVERAGE.png、逐Q证据、每簇统计、环境/源码/分区哈希和审计。协议`baseline/incremental_dedup/CLUSTER_COVERAGE_PROTOCOL.md`；入口`cluster_coverage.py`及自动进度/审计绘图`cluster_coverage_report.py`。大向量/百万分区标签留在忽略缓存，提取标签后仅清理本次官方分区副本，历史数据未改。

### 17.10 LAION 球面 K-means 聚类方式对照完成（2026-10-27）

- 用户明确批准仅改变聚类方式的对照。固定原始 Q 协议 LAION 图片 S=1M、文本 Q=10K、K=1000、tau=.35、seed100，仍对 S∪Q 联合聚类，Q 内重复保留。完整 S 正例5549；输入、ID、标签均与此前诊断一致。
- 现有 NeMo 1.3.0 stage.setup 创建同一 cuML 后端；共同 k-means|| 初始化后单位化，成对 L2/球面从相同中心出发，每次调用一次 Lloyd 更新，仅球面每轮重新单位化中心。统一位移平方和≤1e-4、最多300轮；L2第249轮、球面第256轮达到停止条件。共同初始中心不同于旧官方运行，旧官方分区仅作历史参照；另增加同初始化的一次原生 L2 fit 锚点。未修改第三方安装或生产查询代码。
- **改善很小**：成对 L2 1/10000条Q进入含S簇，0/5549正例覆盖；球面9/10000进入含S簇，2/5549覆盖（0.03604%），净增加2条。球面仍有9991条Q进入完全无S簇，其中5545条为正例；其余2条正例虽有同簇S，达标对象仍在簇外。原生L2锚点也是1条Q有S、0覆盖；历史官方L2为0条Q有S、0覆盖。
- 此结果表明本次 LAION 工作点仅改余弦球面聚类不足以解决漏检；大量文本Q与图片S仍分开。单簇穷举覆盖诊断不代表完整官方端到端质量/吞吐，也不外推全部种子、簇数或其他数据集。S-only分区及多簇查询仍未在本任务执行。
- GPU0独立后台完成聚类/覆盖计算约232秒。独立CPU单步Lloyd/球面校验、3个新分区各10128条FP64中心分配（全Q+128S）、全部有效S witness、每分区32条簇内穷举抽查通过；40000条保存记录、轨迹、来源哈希和同卡进程审计通过。百万标签/中心留在忽略缓存。
- 结果`V100/semantic_dedup_incremental/20261027_spherical_control_v1/`，含REPORT、SUMMARY、CLUSTERING_CONTROL.png、逐Q/逐簇证据与审计；协议`baseline/incremental_dedup/SPHERICAL_CONTROL_PROTOCOL.md`。绘图因NeMo环境缺少matplotlib首次失败，计算结果完整保留；用现有TCR完成CPU绘图并加入回退，未重测或安装依赖。测量源码快照、失败记录和报告恢复记录均保留。

### 17.11 组会周报与新旧协议曲线合图（2026-10-27）

- 用户要求将最新Ours（三数据集九面板、含SIFT全部10K）与最初正式NeMo结果合为一图，并简要总结增量场景下重复全量处理、单簇漏检和LAION跨模态分簇问题。仅复用实测CSV，不启动新评测。
- 新图`V100/semantic_dedup_incremental/20261027_weekly_v1/QPS_RECALL.png`包含最新Ours63配置及历史NeMo35配置，纵轴log10并显示10的幂，保留IQR/召回范围与精确率N/A标记。NeMo LAION/SIFT 10K缺测明确标注；旧图与原始结果的哈希不变。
- 图例/脚注明确Ours为原始Q、NeMo为批内去重后的Q，两轮ID及分布不同，属于探索性合图，不计算同口径加速倍数。横轴保持去重删除决策召回率，不用ANN recall@10。初始准备费用与每批计时分离。
- `WEEKLY_REPORT.md`给出简洁分点汇报及Ours Q10K/召回≥95%的最快实测表：LAION97.06%/32.12万QPS，T2I97.72%/115.30万，SIFT96.57%/247.09万；删除精确率均1。结论限定于已测官方流程和工作负载，保留球面聚类仅2/5549覆盖的证据。
- 绘图入口`draw/draw_incremental_weekly.py`；98配置、QPS公式、IQR/召回范围、来源和输出哈希检查通过，PNG已目视检查。来源与检查在PROVENANCE，完整合图数据在PLOT_POINTS。

### 17.12 T2I / SIFT 组会展示及 SIFT NeMo 10K 假设外推（2026-10-27）

- 用户决定本次仅呈现 T2I / SIFT，SIFT NeMo 不重测，并要求补齐10K示意点。新增 `20261027_weekly_v1/QPS_RECALL_T2I_SIFT.png` 与 `WEEKLY_REPORT_T2I_SIFT.md`，原三数据集图、周报和来源数据保留不动；本轮没有新性能评测。
- 新图六面板保留67个实测配置，另有5个 SIFT NeMo 10K **假设外推**点：每个K沿用历史Q1000的中位耗时与召回，QPS=10000/该耗时。恒定耗时/召回只是示意假设，未经10K验证，不能作为实测结论或性能预测依据；未补造精确率、IQR、召回范围。
- 图中紫色空心点、独立图例及脚注明确 projected / not measured；CSV evidence 字段和独立 PROVENANCE 区分两种证据。保留新旧Q协议差异说明，不计算同口径加速比。横轴仍为去重删除决策召回率，不是ANN recall@10。
- 入口 `draw/draw_incremental_weekly_t2i_sift.py`；67实测＋5外推计数、QPS公式、来源实测门槛、原周报目录及数据SHA检查通过。仅PNG，无PDF，无原始数据或索引缓存提交。
- 同日展示调整：`--solid` 另存 `QPS_RECALL_T2I_SIFT_SOLID.png` 及配套周报/来源记录，五个外推点改为紫色实心点，移除单独的外推图例；面板说明和脚注仍明确外推未实测。72个点的数据完全不变，原空心点版本和三数据集版均保留，未重测。
- 同日按用户最新排版要求：`--title-note` 另存 `QPS_RECALL_T2I_SIFT_TITLE.png` 及配套记录，外推点改为橙色实心点，外推未实测说明仅放整图标题，不放面板内、独立图例或脚注。外推方法仍保留在周报和来源记录，72个点的数据及全部旧图不变。

### 17.13 SIFT 新增 SemHash / SemDeDup 并启动四方法新口径评测（2026-11-11）

- 用户确认首轮仅SIFT，新增SemHash、SemDeDup，保留NeMo；后续再划分LAION/T2I同模态base，FineWeb/VidaForge暂不启动。此前跨模态实验仅证明阈值检索和分簇现象，不能概括为同模态语义去重效果。
- 用户明确接受正式网格：S1M，原始query ID 0..9999按前100/1000/10000，tau=.95、Q内重复保留、不插入S、精确率门槛.999；正例36/240/2685。Ours top_c1/2/4/8/16/32/64；SemHash expansion_search64/128/256/512/1024；SemDeDup/NeMo K500/1000/2000/4000/8000。2预热+5正式，66配置462次，完整主存Q到主存标记，初始成本单列。同GPU0串行，CPU亲和性8逻辑核。
- SemHash官方0.5.0源19f9c59，Vicinity0.4.6/USearch2.26.6，独立`.venvs/semhash_sift_20261111`。from_embeddings建索引，deduplicate跨集合查询；唯一S/Q记录ID和预计算向量encoder适配，官方候选复算使用FP32。默认内部BF16索引；首次100候选、达到上限时扩到1000。确认问题把100称上限不准确，源码核对后已向用户说明并保留官方默认100→1000。
- SemDeDup源6b41945，隔离`.venvs/semdedup_sift_20261111`继承TCR只读包；局部Faiss GPU1.9.0.post1、NumPy1.26.4（解决旧Faiss ABI）、pandas/submitit等，不修改TCR/NeMo原包。原始GPU球面聚类100轮/seed1234、默认训练采样限制、CPU排序、GPU全簇矩阵；修复原版`.to(device)`未赋值，改source/id顺序并屏蔽Q来源行，输出阈值对齐≥。Slurm调度改成本机串行，全部实际设备/补丁披露。
- NeMo1.3.0完整workflow保留，仅在忽略缓存副本的官方pairwise计算后、max前屏蔽Q来源行，传入history_count；S–S/全簇计算仍保留。未用自写cross-only GEMM替换，也未改安装目录。新图明确Q→S适配版本，不混入旧外推点。
- 小规模SemHash五预算、SemDeDup/NeMo单簇+多簇完整流程、Q–Q仅重复负例、历史不插入Q、阈值等号/空历史簇检查通过，结果`20261111_sift_integration_v1/`。协议与入口`baseline/dedup_extensions/`；新正式目录`V100/semantic_dedup_incremental/20261111_sift_four_methods_v1/`。
- 后台队列按SemHash→Ours→SemDeDup→NeMo串行，PROGRESS.md/json显示实际完成数；结束后自动逐条标记审计、绘图与成本/内存表，只有完整审计通过才记complete。CPU内存为进程树RSS采样（共享页可能重复），GPU为进程显存采样，两者都可能漏瞬时峰值。任务完成状态以运行目录为准，启动不等于完成。

- 用户要求先查看已完成三方法，新增独立预览`V100/semantic_dedup_incremental/20261111_sift_three_methods_preview_v1/QPS_RECALL.png`，绘图入口`draw/draw_dedup_three_method_preview.py`。51配置/357次含预热的逐条标记、参考标签、混淆矩阵和绘图统计核对通过；所有正式点精确率100%。三batch、重复召回横轴、QPS纵轴10的幂次，保留全部实测点及误差条；SemHash同召回点重叠。预览不含NeMo，完整四方法硬件/成本审计待后台完成；没有启动新测量或改动运行中代码。

- 后续源码核对澄清：SemDeDup官方`compute_centroids`发现已有`kmeans_index.pickle`会加载并跳过训练，再给输入分配簇；本轮适配器显式每次新目录，fresh S∪Q聚类属于已选评测流程，不能由此声称算法无法复用中心。固定S中心/分区后接入新Q的增量版本尚未实现和测量。USearch2.26.6搜索宽度取max(expansion_search,返回候选数)，默认100候选限制低预算扫描；connectivity16为当前后端默认参数，底层默认容量2倍，不能等同实际平均度数。用户要求试低连接度，具体4/8/16×原三batch×原五预算建议见`baseline/dedup_extensions/SEMHASH_DEGREE_PROTOCOL.md`，待明确网格确认，未启动新性能测试。

- 用户明确要求下一轮SemDeDup复用历史聚类：固定S训练中心和分区，新Q只分簇后处理；尚未实现或测量。用户提出按每query找回全部阈值重复对象的比例再平均，用于train-test泄漏/可能删除训练样本的场景；此为重复对宏平均召回，区别于既有query删除决策召回。讨论记录`baseline/dedup_extensions/PAIR_RECALL_DISCUSSION.md`说明空真值N/A、macro/micro/训练ID并集指标、原ANN Recall@10固定10分母，以及各方法需返回完整匹配ID、重做全量pair GT和完整输出计时。新任务/网格尚待锁定，旧图不改口径，SemHash降度正式网格仍未确认。

## 18. Similarity join优势验证（2026-10-23）

- 用户同意将最新版计划落盘并开始执行；定位为PyTorch＋自定义CUDA的GPU IVF-RaBitQ，解释性能来源、显存/完整任务成本及适用边界。计划`baseline/SIMILARITY_JOIN_ADVANTAGE_PLAN.md`完整列出P1/P2/可选任务，已有完整曲线复用，不重复扫描。
- 首轮具体网格已明确确认：T2I/SIFT各1M、同GPU5、独立进程串行、P0固定索引/cosineGT/k10。T2I两batch top_c48/v6q32/no-context；SIFT小batch40/v9q32、大batch32/v8q64/context；仅比较当前扫描backend的reference/histogram路由。
- 新代码`baseline/similarity_join_analysis/`补齐histogram阶段回放。24项合成正确性通过；正式8个部署阶段点及4个固定10K调度点完成，ID/分数与原查询一致，索引指纹一致。GPU采样未见同卡其他进程；CUPTI/event与正式计时分离，回放ID cast归入metadata阶段且回放墙钟另列。
- 固定同一10K query/backend/top_c/context，10×1000 vs 1×10000：T2I30.792/13.613ms（2.262×），SIFT11.738/6.194ms（1.895×）。候选簇/ID/分数逐元素相同，正反序所有组保留，最大/最小组比≤1.008。输出缓冲共同预分配，写回GPU输出copy计时；不同于历史split-sum QPS。
- T2I部署点扫描量约23802/23768每query接近，tile填充率.600→.939，histogram CUPTI扫描约2.353→1.179us/query；支持批量执行效率提高，但不能独立归因于共享。路由event在四场景均下降，而相同场景扫描kernel时间接近。
- 小batch部分正式pipeline组在反序后仍有波动（SIFT histogram最大/最小1.504），全部保留并标注，不覆盖历史性能曲线。逻辑读取量不是物理DRAM字节；本轮没有新跨baseline速度结论、显存结论或单query/非融合消融。
- 产物`V100/similarity_join_analysis/20261023_stage_v1/`：REPORT、STAGE_TIMES.csv、QUERY_STAGE_TIMES.png、FIXED_QUERY_BATCH.png、VALIDATION及完整原始工作量/trace。后续优先多query共享、融合top10消融和三方法显存审计，具体网格另行确认。生产kernel和原版保持不变，已有未提交建索引文件保留，仅记录SHA。

### 18.1 T2I 融合 top-10 消融完成（2026-10-23）

- 用户明确确认T2I1M、batch1000/10000、P0索引、top_c48、cosineGT/k10；v6q32 alias、histogram、无context，单GPU5。先进行融合消融；多query共享仍为下一项。
- 实现`baseline/similarity_join_analysis/fusion/`：非融合写出实际候选分数、每query–cluster一个warp独立top10；相同WMMA与候选，同分稳定按原顺序。正式融合对照直接使用生产v6。24项合成检查和memcheck（0 errors）通过；正式P0七张量指纹、候选、局部/最终ID及分数一致，Recall .95390/.95030。
- 完整连续查询六组正反序均值：融合2.964/13.623ms，非融合3.363/18.380ms，吞吐倍率1.135×/1.349×；各组最大/最小≤1.006。计入预处理/选簇/元数据/路由/全部动态分配/评分/局部与全局top10。该回放连续计时不替换历史split-sum QPS。
- 非融合有效候选分数90.80/906.68MiB、安全容量218.81/2188.07MiB；共同局部输出3.66/36.62MiB。容量只用索引最大48簇长度计算，静态准备5.373ms单列，查询仍动态分配和计算前缀。此空间证据只针对当前对照，不代表三方法完整显存优势。
- CUPTI诊断：非融合评分1.990/10.424ms＋独立选择.613/5.918ms，融合扫描2.315/11.782ms。评分解耦本身更快，完整查询仍较慢；不能把所有差值归于物理DRAM流量或直接解释CAGRA差距。
- 结果`V100/similarity_join_analysis/20261023_fusion_v1/`：REPORT、FUSION_ABLATION.png、原始JSON、工作量/CUPTI gzip、GPU监控和检查记录。生产kernel/default未改；下一步多query共享公平消融及完整显存对照，新增网格先确认。

### 18.2 查询共享粒度消融与报告要求（2026-10-23）

- 用户要求之后每轮详细按“目的、对照、结果、原因、结论边界、下一步”说明，明确已有设计消融与新增生产加速的区别，不只列加速比。
- 已确认T2I1M、两个batch、P0/c48/cosineGT/k10/v6q32/128线程/histogram/no-context；对比当前32条共享（24KiB）、同容量控制32条共享（32KiB）、两组16条分别加载（32KiB）。固定WMMA/候选/融合top10，避免混入单query空行填充与Tensor Core变化。
- 实验代码`baseline/similarity_join_analysis/sharing/`已实现；24组合成局部及最终ID/分数一致，memcheck零错误。GPU2/6正式启动前均被其他任务占用，独占保护退出，历史尝试保留。当前正式运行状态见`V100/similarity_join_analysis/20261023_sharing_v1/T2I.json`；尚未归档成功结果时不能宣称得到加速。
- 新报告将区分同容量复用效果、容量影响和当前整体方案效果，并报告逻辑加载/共享内存/寄存器。逻辑加载不是物理DRAM流量；只检验16→32条共享，不是完整单query消融。生产kernel/default未改。
- 因八卡持续占用，新增`sharing/queue.py`后台等待稳定空闲窗口（两次相隔15秒），最多12小时；独立尝试目录、正确性和同卡竞争审计通过才生成报告。实际状态看结果根目录`QUEUE_STATUS.json`；成功后`RESULT_POINTER.json`指向最终报告/图，不要把本文的实现完成当成测量完成。结果自动Git仅包含该运行目录，其他暂存或分支变化则停止同步；同步状态在`.cache/sharing_ablation/20261023_sharing_v1_git_sync.json`。

**本轮最终状态：已完成。** GPU7的`formal_attempt_001`监控发现同卡其他进程，整次排除；GPU2的`formal_attempt_002`独占审计通过，为最终结果，队列已结束。T2I小/大batch，当前32条共享3.002/13.621ms、同容量32条共享3.396/16.273ms、两组16条独立加载3.690/17.974ms。ID/分数/Recall及候选一致；Recall .95390/.95030。

- 同容量共享吞吐收益1.086×/1.105×；当前24KiB相对同容量控制32KiB为1.131×/1.195×；整体相对独立加载1.229×/1.320×。三个kernel每线程寄存器均72；逻辑编码加载减少36.0%/48.3%。既有重复加载/解码减少，也有更小片上工作区的收益，不能全部归因于带宽；没有实测DRAM/实际occupancy。
- 小batch当前版本正反序追加后9组最大/最小1.111，全部保留，不把1.229×作为精确稳定常数；其余两小batch控制最大/最小≤1.010，大batch三版本≤1.004。完整连续墙钟不能直接替换历史split-sum曲线，也不能和融合收益相加。
- 结果报告/PNG在`V100/similarity_join_analysis/20261023_sharing_v1/formal_attempt_002/`；原始受干扰尝试保留。源码在运行时的hash及验证记录保留，后续仅修复队列生成文本日志末尾空行导致Git检查失败的问题，不改CUDA或评测逻辑。计划下一步优先三方法完整显存审计，具体网格再确认。

### 18.3 T2I 完整显存首轮（Ours/CAGRA，2026-10-23）

- 用户明确同意先做T2I1M、两个batch、cosine GT/k10、Recall≥.95，单空闲V100独立进程串行；Ours固定P0/v6q32alias/histogram/no-context/c48，CAGRA复用历史达标最快配置(128,48,4)/(512,192,1)，建图32/64/NNDescent20不变。协议/入口在`baseline/similarity_join_analysis/memory/`。
- GPU0完成每方法3次fresh-build显存诊断和额外独立无RMM插桩查询计时准备。两方法均通过质量门槛：Ours .95390/.95030，CAGRA全部检查小batch .95000–.95120、大batch .95827–.95882。未声称实际Recall完全相同；CAGRA重复搜索存在自然非确定性，逐次记录并以CPU原向量核对距离。
- Ours结构存储264.32MiB，query-ready活跃272.44MiB；原程序保留FP32 base时1035.38MiB，释放后同索引ID/分数严格不变。CAGRA直接借用FP32输入，必须保留owner；数据+图885.01MiB。错误释放输入及过严重复搜索确定性检查的开发失败均保留，正式入口已修复。
- 分配器可见查询峰值：Ours小/大287.52/383.86MiB，CAGRA885.85/893.44MiB，相对减少67.5%/57.0%；额外动态空间Ours14.32/103.79MiB，CAGRA .08/.80MiB，空间收益主要来自较小常驻表示，不能归因于Ours动态任务数组更小。
- 三次构建峰值相同：Ours9267.18MiB、CAGRA1770.02MiB；Ours约5.24×。池预留仍为9924.00/2037.88MiB，活跃分配少不等于当前进程把所有空闲池内存交还GPU。未改变生产释放策略，后续可在索引交付边界审计一次清理成本。
- 独立连续查询计时Ours2.998/13.565ms、CAGRA4.549/72.644ms，333.6/737.2k vs219.8/137.7k QPS，3组max/min≤1.012。本次完整墙钟不覆盖原split-sum曲线；单次无插桩准备构建时间11.095/16.865s仅作附带记录，不替代历史三次建索引结论。
- 已知1MiB分配、释放、峰值及torch storage去重检查通过；GPU监控未见同卡其他进程，P0指纹一致。PyTorch/RMM各统计经过其资源的分配，CUDA context/库及绕过资源的分配可能不覆盖；进程采样峰值只作下界，不能叫完整物理显存精确峰值。
- 正式结果`V100/similarity_join_analysis/20261023_memory_v1/formal_002/`：REPORT、PNG、CSV、AUDIT和八个worker原始结果。Ours复用formal_001成功worker；首次CAGRA在测量前因监控辅助函数间接导入torch失败，改独立监控检查后完成；旧runner源码快照、SHA、选择映射保留。
- cuVS IVF-RaBitQ审计：本地有C++可执行文件/源API，无Python对应接口；旧SIFT原始L2和T2I低召回结果不能直接用于同cosine门槛比较。源码大量cudaMallocAsync绕过RMM，须额外审计异步CUDA池计数。当前完成可行性/计数覆盖审计，尚未实现/跑完该baseline的新正式显存worker；SIFT/LAION扩展也未启动。

### 18.4 论文口径索引存储图与周报（2026-10-27）

- 用户要求按cuVS IVF-RaBitQ的Storage Requirement口径复用既有数据绘图，并生成组会周报；本次无新GPU评测。
- 新图`V100/similarity_join_analysis/20261027_storage_weekly/INDEX_STORAGE_COMPARISON.png`：T2I1M，两方法已测Recall均≥.95，Ours索引数据264.32MiB、CAGRA885.01MiB，比例29.9%、减少70.1%。堆叠区分原始向量、量化编码、辅助数据和图结构。
- Ours为244.14MiB编码＋20.18MiB辅助信息；CAGRA为762.94MiB原始FP32向量＋122.07MiB图。计入Ours200→256维补齐，按唯一storage求和；CAGRA逻辑数组总量与本轮常驻分配相等。该图排除查询/构建工作区、额外框架活跃分配和内存池预留，与先前272.44MiB运行时常驻量分别解释。
- `WEEKLY_REPORT.md`含可直接汇报的正文及图解；`STORAGE_COMPONENTS.csv`、`PROVENANCE.json`保留分项和来源。绘图入口`draw/draw_index_storage_weekly.py`检查三次库存明细一致、质量达标、字节求和及历史产物SHA不变，PNG已目视检查。
- 结论限于已测T2I/current FP32 CAGRA及查询必需存储；Ours构建峰值较高，生产自动释放策略仍未改。本轮未扩充SIFT/LAION或cuVS IVF-RaBitQ的显存结果。

### 18.5 三数据集存储与构建/查询峰值扩展完成（2026-10-27）

- 用户确认LAION/SIFT各1M、Ours与FP32 CAGRA的存储扩展，并追加构建/查询峰值。GPU0独立进程串行，每方法3次fresh build、每batch预热2次后3次峰值；T2I复用18.3原始记录，无新QPS或预算扫描。协议`baseline/similarity_join_analysis/memory/EXTENSION_PROTOCOL.md`，入口`extend.py`/`extend_suite.py`。
- 论文Storage Requirement口径：SIFT Ours/CAGRA 145.50/610.35MiB，减少76.2%；T2I264.32/885.01MiB，减少70.1%；LAION513.65/2075.20MiB，减少75.2%。SIFT/LAION额外计入已接纳静态context 4024004字节，底层数组引用去重。LAION部署对象同时支持两个batch，大batch不用context但保留供小batch使用；T2I无context。
- 分配器可见查询峰值，小/大batch：SIFT Ours164.15/237.15MiB、CAGRA610.92/616.04MiB；T2I287.52/383.86 vs885.85/893.44；LAION549.14/794.81 vs2077.23/2095.53MiB。各场景Ours低约57.0%–73.6%。
- 构建活跃峰值SIFT8805.83/1220.70MiB，T2I9267.18/1770.02MiB，LAION12298.95/4150.39MiB；Ours约7.21/5.24/2.96倍，构建期仍更占空间。活跃量、池预留、进程采样下界分列，不能据此声称未经释放的生产程序物理显存更小。
- 质量：Ours六配置Recall均≥.95且P0、释放原始base前后ID/分数一致。CAGRA SIFT和T2I、LAION小batch均≥.95；LAION大batch三次fresh build后Recall .94946–.95018，固定历史参数(256,80,2)保留，**不能宣称全部配置严格达到.95**。图注明约95%，没有增预算补点。CAGRA距离经CPU原向量核对；三次库存字节一致、运行源码哈希一致、GPU监控无同卡竞争。
- 产物`V100/similarity_join_analysis/20261027_memory_extension/formal_001/`：`INDEX_STORAGE_3DATASETS.png`、`RUNTIME_MEMORY_3DATASETS.png`、REPORT、WEEKLY_REPORT、CSV、AUDIT和12个新增worker全部记录。绘图入口`draw/draw_memory_three_datasets.py`，T2I六个历史memory worker溯源一并保留。两张PNG已目视检查，历史图保持不变。
- 本轮完成已有实现的空间验证，生产kernel/自动释放策略未变；下一步可补cuVS IVF-RaBitQ或分析构建工作区，需另行确认具体评测网格。


## 19. 新 similarity join 计划与 Hitcher 正确性接入（2026-10-29）

- 用户区分导航图与 kNN 图：导航邻接表不能直接作为 self-join 结果。新计划 `V100/similarity_join_analysis/Similarity_Join_Evaluation_Plan.md` 将跨集合 Ours/Hitcher/Jasper 与 self-join Ours/cuVS NN-Descent/Tagore GNN-Descent 分开，后者提取剪枝前近邻图并输出全部 N×k、排除相同 ID。旧 GPU-only QPS 与新 host-to-host 完整输出口径分开；self-join 的 SIFT L2 尚需与既有 cosine 流水线明确对齐，不能直接混用。
- 用户最新要求：先完成 Hitcher 正确性接入，**直接使用论文 Zenodo DOI `10.5281/zenodo.18065757`**。当前正式1M性能网格尚未获确认，不能将此前提出的 T2I sweep 视为已授权。Jasper/NN-Descent/Tagore 未启动。
- 该 DOI 对应 Init Release 版本18065758，zip SHA256 `250cb6dedd1df82cd09a3a8d598d74b6f3ad34828e0b596899a3ce124ae751a0`。744文件逐项校验，归档原件在 `.cache/similarity_join_20261029/zenodo_original/`，工作源码在同级 `Hitcher/`。GitHub匹配核对只作来源记录，版本由Zenodo固定。
- 接入代码 `baseline/hitcher_adapter/`，`prepare_source.py` 从归档应用 `result_completion.patch`；保留官方CC距离kernel和hitch-ride调度。归档中的CC局部top-k调用被注释、CPU/GPU最终结果合并未接通；补丁恢复现成局部选择、打包输出容量/完整回传、query和原始ID映射、线程安全合并后再完成任务，并限制无用缓存页。另有oneTBB/CUDA头文件兼容修复。后续必须披露适配并把选择/传输/合并全部计时。
- V100/CUDA12.4/sm70编译成功，官方benchmark_stream与正确性入口均可用。最终 `V100/similarity_join_analysis/20261029_integration/correctness_002/`：合成4096 base、65 query、128/200/512维、5配置×2重复，共30项通过；全簇/部分簇、pack1/8、CPU分担、大簇512向量分页均覆盖。精确候选top10 ID一致率100%，FP64 cosine附加核对也100%；最大L2分数误差3.96e-7，重复ID哈希一致，相同向量不同ID保留。CPU确实执行任务，memcheck零错误。
- `REPORT.md`/`AUDIT.json`/来源manifest/原始日志完整归档。当前仅验证单GPU FP32归一化L2/cosine排名的CC路径；未测百万性能、多GPU、int8、QC或超显存换入换出。correctness_001也成功，最终链接后重跑002确保运行前后共享库和代码哈希一致。没有新的跨baseline性能结论。


### 19.1 T2I 百万规模 host-to-host 首轮已启动（2026-10-29）

- 用户在正确性接入后明确要求开始百万规模验证，沿用此前提出的T2I网格，完整协议`baseline/hitcher_adapter/FORMAL_PROTOCOL.md`。1M/独立query1000和10000/cosine GT/k10；同GPU2、24逻辑核亲和性；Hitcher nlist1000/100K训练/20轮/seed100，官方FP32 CC/hitch-ride/CPU offload，nprobe1/2/4/8/16/32/64/128/256/512/1000；Ours固定P0、v6q32 alias/histogram/no-context，历史25档top_c。预热2次+测量5次，host query提交到host完整结果，报告中位数/IQR，所有选择/合并/传输计入；旧GPU-only图不替换。
- 新计时入口28项小规模正确性通过，输入/GT指纹一致。Hitcher单次准备22.184s（CPU训练14.894/分配6.321/布局.347/写出.582），索引`.cache/hitcher_1m/T2I/hitcher_n1000.*`及manifest已保存，后续预算复用。Ours单次准备11.667s，七张量P0一致，缓存`ours_p0.pt`；单次记录不替代历史三次构建结论。
- Ours50配置完成，Hitcher小batch前7档完成（probe32/64 Recall .9004/.9473）。formal_001因Ours环境PATH缺ninja在测量前失败，修复环境后formal_002续跑；probe128时GPU2出现其他进程，保守排除该配置并停止后续。有效配置与受干扰尝试全部保留，尚不能称完成百万网格。
- `baseline/hitcher_adapter/queue.py`后台等GPU2独占窗口，最长12小时，使用同卡/同CPU亲和性/同索引/同数值实现，继承已通过监控的50+7配置、补15配置，再次竞争则另存尝试继续；无授权的新参数不扩展。结果根`V100/similarity_join_analysis/20261029_hitcher_1m/`，看`QUEUE_STATUS.json`及current_run的WAIT/STATUS；成功后RESULT_POINTER指向最终报告/PNG，自动只提交本任务结果目录。当前实际完成状态以这些文件为准。
- Hitcher的官方10ms top组批等待及本地补齐的主存合并可能影响有限batch吞吐，当前未做阶段profiling，不把整体差距归因于kernel。构建/加载/缓存准备单列，内存仅CPU/GPU进程采样下界。LAION/SIFT/Jasper/self-join本轮未扩展。


### 19.2 T2I 1M Ours / Hitcher 正式验证完成（2026-10-30）

- 正式产物指针 `V100/similarity_join_analysis/20261029_hitcher_1m/RESULT_POINTER.json` 指向 `formal_004/`。Ours 50档、Hitcher 22档全部完成，所有配置输出ID合法且无重复；原始点、逐档JSON/日志、GPU监控、输入与源码指纹均保留。受GPU竞争污染的 formal_003 尝试明确标为失败/排除，受影响预算在 formal_004 重测。
- 新图 `formal_004/QPS_RECALL_OURS_HITCHER.png`，结果表 `ALL_POINTS.csv`，分析 `REPORT.md`。采用论文Zenodo Hitcher、已披露输出适配、T2I 1M、独立query 1K/10K、cosine GT/k10；预热2次、正式5次，中位数QPS；host query输入到host完整近邻输出，包含传输、任务准备、搜索、局部/全局top-k和合并。
- 在有限实测配置中，达到Recall门槛的最快点：batch1000，Recall≥.90时 Ours 338,010 QPS（top_c24）、Hitcher 10,705（nprobe32）；Recall≥.95时 301,555（top_c48）vs3,100（nprobe128）；batch10000，Recall≥.90时1,041,522（top_c24）vs5,657（nprobe64）；Recall≥.95时664,157（top_c48）vs2,707（nprobe128）。Ours最高实测Recall .989（batch1K）/.98796（batch10K）；Hitcher nprobe1000 Recall1.00000/.99999。点稀疏处不插值，有限网格结论不代表全局调参最优。
- 单次构建/准备观察值：Hitcher22.184s（训练、分配、布局、序列化），Ours11.667s（base上传、聚类、量化、布局）及额外保存缓存0.387s。它们不是重复fresh-build均值。进程采样CPU/GPU峰值见REPORT，属于采样下界。Hitcher批次组建等待、CPU分担、GPU扫描、回传和结果合并尚未分阶段profiling；不能把整体差距单独归因于某个kernel。
- 队列完成测量及绘图后，自动提交曾因CSV CRLF被Git判为尾部空白而停止；点表已规范为LF，评测文件与记忆文档已在commit `3bf9e3a`提交并推送。`QUEUE_STATUS.json`状态为complete。

### 19.3 Ours / Hitcher 同为 nlist=2000 的三数据集 host-to-host 比较完成（2026-10-30）

- 用户在 Hitcher 比较中要求两种方法统一 `nlist=2000`，并最终确定按完整主存输入到主存 top-10 输出口径，T2I/LAION/SIFT各1M，独立 query 前1K/10K，cosine GT、Recall@10，每个搜索点预热2次、正式3次取中位数。8卡服务器选择 GPU0；所有正式运行按数据集、方法串行。
- 正式产物根 `V100/similarity_join_analysis/20261030_equal_nlist_2000/`。Ours在T2I/SIFT各50点（25个历史top_c×2 batch）、LAION 88点（44个历史top_c×2 batch）；Hitcher每数据集26点（13个nprobe×2 batch）。每种方法每数据集fresh build三次。图 `QPS_RECALL_OURS_HITCHER_EQUAL_NLIST.png`，报告 `REPORT.md`，完整266点表 `ALL_POINTS.csv`，门槛摘要 `RECALL_TARGETS.json`。协议 `baseline/hitcher_adapter/EQUAL_NLIST_PROTOCOL.md`；入口为 `ours_equal_nlist.py`、`suite_equal_nlist.py`、`draw_equal_nlist.py`。
- 查询计时都从host query提交开始，到host得到完整top-10 IDs/scores结束；包含方法所需的CPU/GPU调度、传输、预处理/任务准备、搜索、局部与最终top-k和同步，排除文件读取、归一化、GT、输出文件写入、JIT及建索引。Hitcher保留其CPU/GPU协同实现（16 worker、24 CPU核亲和）；Ours使用已接纳的GPU IVF-RaBitQ搜索路径。此结果与旧GPU-resident QPS图口径不同，不应拼接。
- 在各自实测网格中最快且Recall≥.95的点，Ours QPS在六个数据集/batch组合都高于Hitcher；表观比值41.5×–243.0×，但LAION Hitcher nprobe点从Recall .918跳到.991，门槛比较不是严格等Recall。Recall≥.98门槛下各实测QPS比值48.2×–86.9×，实际Recall仍列在报告中。Ours最高Recall为T2I .98796–.989、LAION .98703–.9874、SIFT .98553–.9867；Hitcher高nprobe下达到 .9993–1.0，QPS更低。结论仅限已测网格。
- 三次fresh build中位秒数，Ours/Hitcher：T2I 10.97/42.82、LAION 24.56/53.67、SIFT 9.88/45.11。Ours计入full-base H2D、聚类、量化、布局和静态上下文准备；Hitcher计入训练、分区、簇布局与索引写出，源base文件读取在计时外。
- 正确性：Ours全部正式IDs合法、无重复，重复结果哈希稳定，三次重建指纹与接纳P0相同。Hitcher除LAION nprobe=1外所有点IDs合法无重复，返回L2分数与原始向量独立核对最大误差T2I `2.75e-7`、LAION `6.49e-7`、SIFT `8.26e-8`。LAION nprobe=1 每次b1K有4个invalid/3个重复、b10K有21个invalid/15个重复，原始值保留但不进图和门槛表。T2I首轮完整结果保留，但最终图采用 runner 更新后的全范围重跑以保持来源哈希统一。SIFT首轮因GPU竞争而保留为失败，随后同卡完整重跑；采用重跑26点，无竞争。LAION最初nprobe=1导致runner中止的失败尝试亦保留。
- 相同nlist只控制簇数；Ours各向异性聚类与Hitcher FP32 IVF-Flat训练生成的簇中心/分区不同。`top_c`与`nprobe`也不是对应工作量。新报告没有把差异归因于纯kernel，也没有搜索协议范围外的最佳参数。

### 19.4 Hitcher候选复用、warp分工及旧截图更正（2026-11-22）

- 用户询问Hitcher按候选划分warp时，查询存放、候选跨查询复用和距离计算。只读核对Zenodo工作树`faiss/gpu/impl/IVFFlatScan.cu::IVFFlatScanHCC`，距离scan结构体与归档原件逐字一致；没有新性能评测或kernel修改。
- GPUWorker::searchBottomCC先gather本批不同查询到GPU全局内存query_vecs，并传递query_local_ids/query_offsets。每个HCC block处理一个list任务及其查询组，256线程/8warp；各warp分到不同连续候选段，依次遍历段内候选。FP32 CodecFloat每次读1维，lane按lane+32t分担维度；每读候选某维到线程局部值，内层展开循环用于组内全部查询的同维距离累加。每线程保留dist[NumQ]，最后逐query做warpReduceAllSum，lane0将距离写入全局allDistances，再独立top-k。查询按queryIds从全局数组取值；FP32 codec的shared字节数为0，没有显式shared查询/候选tile。线程私有值的具体寄存器/溢出情况未采编译或硬件证据。
- 当前归一化FP32 L2路径执行sum((q_d-x_d)^2)，与cosine排序等价；候选读取在组内共享，距离累加器各query独立。不能说一个warp只负责一条query，也不能把一个候选的单个距离复用于不同query。
- 对比当前Ours：query和16候选编码tile放shared，warp处理16query×16候选的WMMA评分片段；共享候选tile跨计算warp复用，并融合局部top10。截图中“同簇只能由一个block处理、640query由同block做10轮”属于旧版描述；接纳的v6/v7/v8/v9已有expand_query_tiles及tile_tasks/tile_bases，同簇不同query tile可交给多个block。T2I/LAION采用q32，SIFT大batch采用q64，不能统一说每block64query。性能优势仍需对应配置/工作负载证据，源码分工不直接给出加速比例。
- 用户要求图风格参考六面板例图，更新绘图脚本：每个子图都显示 recall@10 刻度与标签，横轴裁到0.85–1.00，纵轴保留QPS对数刻度，用户随后要求主刻度显示为10的幂次；数据与266个原始点不变。


### 19.4 Jasper 三数据集 GPU 常驻查询评测完成（2026-10-30测量，10-31归档）

- 用户要求按新similarity join计划接入Jasper，并将结果加入最新五方法ANNS图，另报建索引时间；已明确同意具体三数据集1M/两个batch/14档beam/3次fresh build网格，见 `baseline/jasper_adapter/FORMAL_PROTOCOL.md`。本轮采用GPU常驻口径以匹配原五方法图；Hitcher host-to-host结果继续单列。
- 官方commit `a0173f41a0240ff52800b42320fa0132603f9e08`，使用R64/L_build64/alpha1.2、4-bit RaBitQ、量化seed100、FP16图向量和官方末尾精排。固定beam16/24/32/48/64/96/128/192/256/384/512/768/1024/1536，limit=2×beam；独立query、原FP32归一化cosine GT、k10，预热2次＋3×3平均。
- 已用现有CUDA12.9编译sm70，TVM FFI隔离安装，生产Ours代码未改。补丁仅涉及目标架构与R64/L2模板裁剪，官方搜索/构建算法保持。24项小规模正确性通过：128/200/512维、低高beam、重复输出、save/load均核对，返回FP16存储向量L2分数的FP64核验最大误差3.86e-7。
- 运行入口 `baseline/jasper_adapter/runner.py` / `run.sh`，来源和编译证据 `V100/similarity_join_analysis/20261030_jasper_setup/`；正式结果根 `V100/similarity_join_analysis/20261030_jasper/`。GPU0数据集串行，SIFT/T2I/LAION三个数据集均已完成28个正式点（共84点）和3次fresh build。

- 正式三次构建均值（含FP16转换、图构建、RaBitQ量化，不含初始H2D）：SIFT **2.523s**、T2I **7.494s**、LAION **21.194s**。三次原值、构建分项与索引保存+校验时间完整保留；查询使用各自第3次固定图。缓存图保存于 `/tmp/lwx_jasper_indexes_20261030/`，RaBitQ重载需用seed100重建。
- Recall≥.95的最快Jasper点，小/大batch QPS：SIFT **213435/343814**（实际Recall .96460/.96398），T2I **68634/95788**（.96270/.96022），LAION **11563/14531**（.95660/.95426）。对应历史Ours/CAGRA门槛点在本轮表中均更快；此为门槛比较，非严格等Recall同场复测。
- Jasper最大Recall，小/大batch：SIFT .99060/.99233，T2I .99740/.99650，LAION **.97480/.97457**。LAION本轮未达到.98/.99，图止于实测上限，不能补线或认定为方法固有上限。R/构建L/位宽等尚未扩网格。
- 六方法新图 `V100/similarity_join_analysis/20261030_jasper/QPS_RECALL_6METHODS_JASPER.png`，复用第十三轮五方法来源（SIFT小batch Ours为第十二轮），原图保留。索引PNG、REPORT、全部点CSV、门槛表、逐点返回NPZ和来源SHA均归档；x轴0.85–1且每panel有刻度，y轴10的幂次，仅PNG。当前结论为Jasper所测配置构建快、查询弱于Ours/CAGRA历史对照；未宣称完整调参最优。

- 最终 `AUDIT.json`：84个正式点全部通过来源SHA、输入/GT、QPS算术、返回数组及分数核验；9次构建分项之和正确，三份缓存图SHA一致，GPU监测无其他进程竞争。已保存原始输出、计时和失败编译日志，便于复现与后续诊断。

### 19.5 SIFT kNN self-join：cuVS NN-Descent / Tagore 接入完成（2026-10-31）

- 用户明确确认先SIFT100K、通过后1M，原始FP32/D128、L2/k10，主存输入到完整主存N×10输出。单GPU0、方法与规模独立进程串行，每配置一次fresh build；预加载1024行独立数据只用于模块/JIT准备。未运行Ours或扩展参数扫描。新协议`baseline/self_join_adapter/PROTOCOL.md`。
- cuVS沿用26.02.000，degree64/intermediate128/max_iterations20/termination.001/FP32距离；Tagore固定commit`110d480fb483f8a60d166d3e1e34144e57d2b3a3`，K96、两阶段各10轮，官方FP16转换/缩放，保留clock随机初始化，不执行导航图剪枝。两者统一去自身/非法/重复、用原始L2重排并回传，费用全部计入；cuVS Python graph导出D2H及整理前H2D也计入。Tagore准备包含在构图分项，不能把准备栏0解释为无需转换。
- Tagore有重要V100适配：官方默认sm89；直接sm70运行发现反向采样空/末尾数组越界。补边界后小规模Recall仅约.302，定位为手写WMMA fragment坐标在V100上错位，独立矩阵测试248/256不匹配。通过官方矩阵store接口恢复逻辑坐标再供原后续计算，复用shared工作区，适配后0/256错位、2048行带重复向量Recall1.0、memcheck/synccheck均0错误。补丁与失败日志保留；这是Tagore V100适配版，不能称官方sm89原生性能。主存输入替代文件读取，补齐未返回临时分配释放。
- 单次完整任务秒数/Recall@10：100K cuVS **1.711/.999978**、Tagore **.850/.999899**；1M cuVS **17.238/.999830**、Tagore **9.274/.998750**。Tagore1M边界同距宽容Recall .998770。两者质量不同且各一次，暂不宣称严格等Recall稳定加速倍数。cuVS后台队列含GT/核验墙钟51.7秒，Tagore复用GT的队列21.3秒，均已完成。
- GT100K全量、1M固定default_rng100抽样10K对完整1M参考库，排除自身，按L2/ID升序解决边界并列；并列行79/100K与144/10K。SIFT原始整数分量保证该范围FP32 L2精确，禁TF32；每规模16条CPU FP64全库穷举核验通过。四份完整N×10输出全部ID合法/无自身/无重复/满10，所有返回距离CPU FP64复算误差0，GPU监测无外部进程。
- 结果`V100/similarity_join_analysis/20261031_self_join_sift/`含REPORT、SUMMARY、AUDIT、全部输出NPZ/GT、逐阶段日志与监测；接入/失败/WMMA/源码/编译证据在相邻`20261031_self_join_setup/`。完整输出已压缩归档，不依赖临时盘副本；未上传SIFT数据集/完整第三方源码。后台入口`queue.py`已完成，未来可断线续跑，但修改参数应使用新目录。
- 下一步加入Ours同一self-join协议前，需要核对原始L2与现有cosine索引/搜索的适配；不能直接拼接历史独立query QPS或复用其GT。正式多配置、重复评测另行确认。

- 归档审查将布局转换的块同步移至全warp公共路径，完成synccheck与memcheck复查后重跑Tagore100K/1M。最终上述数值采用同步修正版；v1结果/源码/完整输出保留在superseded_layout_v1及对应临时归档目录，不混入最终表。

### 19.6 Ours 原始 L2 self-join 接入检查（2026-10-31）

- 用户要求接入Ours相同原始L2 self-join，再做多次重复/完整耗时–Recall。具体新网格已通过异步问题提交确认，**截至本节更新尚未获答复，未运行100K/1M新性能评测**。协议`baseline/self_join_adapter/L2_COMPARISON_PROTOCOL.md`，不能把既有两个baseline单次授权视为新增Ours/迭代扫描的确认。
- `ours_l2.py`独立路径：归一化副本做原各向异性分区，原始SIFT/512做8-bit残差量化；`l2_scan.py`从已接纳q32/v9和q64/v8生成单独CUDA单元。局部top10之前应用近似内积减数据库范数平方一半、排除自身ID；合并最多64近似候选，按原始FP32 L2精排并以ID打破同距。保留原始向量用于精排，因此不能直接沿用旧编码查询的内存结论。生产cosine代码未改。
- 最终正确性`V100/similarity_join_analysis/20261031_self_join_ours_setup/correctness_002/`：65query/81候选/7簇的空、小、尾部簇局部ID/分数与CPU oracle完全一致；4096行SIFT加入16对重复向量，32簇/10轮/全簇，q32/q64均输出完整4096×10，Recall .9998291015625，ID合法/去自身/无重复，全部返回距离FP64误差0，实际量化评分公式独立核对最大误差1.693e-7。两个kernel最终ID完全一致，memcheck/synccheck均0错误。
- `correctness_001`运行时检查脚本更新，其末尾脚本SHA不代表已加载旧脚本，仅保留过程记录；最终结论采用源码稳定的002和sanitizer。新worker用1024行核对cuVS/Tagore的2/20轮参数接口及完整输出，四例通过；未用于性能结论。
- `l2_worker.py`与`l2_suite.py`准备重复fresh任务、全量FP64输出审计、来源指纹、断线后台续跑。队列默认只打印计划；待确认网格为两个100K门槛，1M Ours两batch×10档top_c×3次、cuVS/Tagore各5轮数×3次，共90个1M任务。队列尚未启动，统计汇总及耗时–Recall图待实际数据完成后生成。
- 当前home仅约200MB可用，编译/完整新输出放`/tmp/lwx_self_join_l2/`，源目录记录JSON/报告/SHA。临时输出仍需后续持久归档；不上传数据集、索引或全第三方源码，不代为提交其他未完成的构建优化文件。

### 19.7 Ours-only SIFT L2 self-join 后台评测启动（2026-10-31）

- 用户在要求继续百万评测后纠正范围：**两个baseline已测完，本轮只补Ours，复用cuVS/Tagore单次参考点**。未启动baseline重测。`L2_COMPARISON_PROTOCOL.md`已更新；旧拟定的三方法90次扫描不再是本轮范围。
- `l2_suite.py`默认Ours-only，两个100K检查后执行1M两batch×10档top_c×3次，共60次fresh任务。既定数据/原始L2/k10/建索引参数/计时边界未变。使用GPU0、独立进程串行、nohup+setsid后台；启动PID1029344，实际状态以`V100/similarity_join_analysis/20261031_self_join_l2_formal/STATUS.json`和进程为准。
- 100K/2000簇/top_c512门槛已通过：batch1000/10000完整时间1.08571/1.02094s，Recall均.999905；完整输出合法且所有距离FP64误差0。1M已开始输出有效配置，未完成全部重复前不写最终性能结论。
- 两个历史参考点：cuVS NN-Descent17.23784s/Recall.999830、Tagore9.27350s/.998750，来自19.5最终同步修正版目录。本轮只读复用，图中各一个点；Ours三次中位数与范围，明确不同重复口径。
- 新`draw/draw_self_join_l2.py`在队列完成后自动审计60份Ours+2份baseline结果，生成完整任务耗时–Recall PNG、分项图、CSV、REPORT和AUDIT。已用Ours首个1M结果及两份baseline实际数组验证审计入口通过；最终汇总图尚待完整队列完成。
- 本轮启动时home约666MB、临时盘21GB；完整新输出继续放/tmp并记录SHA，未永久归档。源码依赖快照在/tmp的sources中，项目目录只保存小体积元数据。该进度记录是启动阶段，不能视为百万重复评测已完成。

### 19.8 两个self-join baseline分卡正式扫描启动（2026-10-31）

- 用户追问首轮单次与总计划的区别后，明确要求两个baseline现在使用另外的空闲GPU测量。按已说明网格启动cuVS/GPU4、Tagore/GPU5，分别2/4/8/12/20轮×3次，共30次新1M任务；Ours/GPU0原队列继续。旧单次不计入新增重复统计。
- 每个方法内部独立进程串行、nohup+setsid脱离会话；启动PID cuVS1050006、Tagore1050167。cuVS CPU亲和性24–35/72–83，Tagore36–47/84–95（各24逻辑CPU/12物理核）；Ours保持0–95。两新CPU核组分开，但与Ours和主机带宽仍可能共享。三卡同为V100-SXM2-32GB，比较需注明异卡并行和Ours前期点在baseline启动前完成。
- 输入/GT/完整主存计时边界及整理逻辑均沿用已核对版本；源码不变，避免触发运行中队列的来源保护。协议更新`baseline/self_join_adapter/L2_COMPARISON_PROTOCOL.md`。新结果根`V100/similarity_join_analysis/20261031_self_join_baselines_parallel/`，各子目录STATUS给实际进度；LAUNCH/HARDWARE记录GPU UUID、CPU绑定及Tagore库/源码指纹。
- 两方法均已成功完成首个百万输出并独立复查ID/Recall/距离/来源。2轮首测cuVS4.978s/Recall .04421、Tagore3.753s/.03909；低轮数未充分收敛，原始点保留，不能补造中高Recall点。正式结论等三次完成后汇总。
- 新CPU-only后台`draw/watch_self_join_comparison.py --watch`（启动PID1055251）等待全部队列，审计90份新输出、生成全范围/高Recall两张耗时–Recall PNG及报告/CSV。产物目录`V100/similarity_join_analysis/20261031_self_join_comparison/`，STATUS记录等待/审计/完成/失败。原Ours-only历史参考图继续保留。
- 当前为启动与首点核验阶段，不能称全部正式测量完成。新数组继续暂存在/tmp、以SHA溯源，未永久归档。

### 19.9 SIFT 1M 三方法 self-join 正式重复评测完成（2026-10-31）

- 19.7/19.8后台队列全部结束：Ours两batch×10档top_c×3次共60次百万任务，cuVS/Tagore各5档迭代数×3次共15次，另有Ours两个100K门槛。统一最终结果采用90份新测量，历史baseline单次继续单独保留。
- 最终目录 `V100/similarity_join_analysis/20261031_self_join_comparison/`：REPORT.md、ALL_RUNS.csv、SUMMARY.csv、RECALL_TARGETS.json、AUDIT.json、SELF_JOIN_TIME_RECALL_FULL.png及SELF_JOIN_TIME_RECALL_HIGH_RECALL.png。原Ours-only目录中的图使用旧baseline单点，三方法正式对比应引用本目录。
- 完整任务包含主存输入后的格式转换/传输、fresh建索引、Ours全部1M查询、候选整理/原始L2精排及完整主存输出；文件IO/GT/JIT/结果核验及压缩在计时外。每配置3次取中位数、误差条为最小至最大。GT仍为固定seed100抽样10K行对完整1M库，非全百万行GT。
- Recall≥.99且三次均达标的最快实测配置：Ours batch1000/top_c128 **12.832s/.997690**；batch10000/top_c128 **11.866s/.997690**；cuVS迭代8轮 **9.594s/.996600**；Tagore迭代12轮 **6.899s/.992990**。实际Recall不同，属于达标门槛比较。Recall≥.999时Ours大batch/top_c256为13.141s/.999400，cuVS12轮12.134s/.999050；Tagore本轮网格未达标。
- 当前SIFT原始L2完整self-join结果未显示Ours优于两种构图baseline；已有独立query搜索优势不能直接推断为fresh构建加全体自查询优势。结果沿用GPU0/4/5分卡并行，主机CPU/带宽共享，不能将小幅差距视为严格同卡串行结论。
- 90份完整输出均通过SHA、有效ID/无自身/无重复、抽样GT Recall复算及距离核验；worker对全部返回距离做CPU FP64复算，监测无同卡外部进程竞争。完整邻居数组仍位于各RESULT.json列出的/tmp路径，当前仅归档小体积日志、元数据、报告和图；完整数组尚需迁移到持久空间。


### 17.14 SIFT 四方法新口径正式网格完成（2026-11-11启动）

- 已完成用户确认的66配置、462次含预热测量，逐条标记审计通过；正式结果`V100/semantic_dedup_incremental/20261111_sift_four_methods_v1/REPORT.md`及QPS_RECALL.png。
- S1M、原query ID前100/1000/10000、tau=.95、Q内重复保留；Ours/SemHash复用历史索引，SemDeDup/NeMo按披露补丁屏蔽Q–Q删除依据。质量未达标点保留，不外推。
- 初始准备单次观察值、累计成本及CPU/GPU采样内存分开报告，内存限制见报告；只含本轮同口径实测，旧SIFT NeMo 10K外推点未使用。

### 17.15 SemDeDup历史聚类复用、SemHash低连接度重测启动（2026-11-11）

- 用户最终决定继续查询级删除决策召回，不实施范围查询/重复对输出；明确要求执行SemDeDup复用版与前述SemHash低连接度对照。原四方法66配置462次已完成并审计、提交4cbceba；保留原图。
- 新协议`baseline/dedup_extensions/RETEST_PROTOCOL.md`，运行根`V100/semantic_dedup_incremental/20261111_sift_reuse_degree_v1/`。SIFT同S1M/原Q前100/1000/10000/tau.95/精确率99.9%/共同精确标签，主存Q到主存flags，2预热+5正式，GPU0与CPU0–7串行。
- SemDeDup五档K500/1000/2000/4000/8000，只用S做原球面GPU聚类100轮/seed1234并缓存历史CPU FP32分区/元数据，GPU保存中心路由索引。每批仅Q分簇、只处理有Q簇，但涉及簇仍用原官方全(S_c+Q_c)²比较再屏蔽Q来源；没有换cross-only GEMM。初始S聚类、排序/文件与分区缓存成本单列；Q分簇、组织、H2D/簇内比较、判定/主存返回全部计时。保留原始S+分区副本，内存据实记录。
- SemHash连接度4/8/16各fresh建S索引，读回验证配置；expansion_add128，原默认BF16和100→1000候选策略不变；每个batch扫64/128/256/512/1024。保留官方每批记录完全匹配查找表组织成本，不静默优化。
- 合计8份构建、60新配置420次含预热；Ours复用上一轮21配置，报告标明历史实测。小规模SemHash3连接度×5预算全部通过；SemDeDup1/4簇各3独立批次，同簇FP64删除一致、Q-Q不影响、阈值等号/空历史及缓存不变性通过。百万正式每配置首轮CPU FP64穷尽同簇核验在计时外。
- 后台nohup独立session已启动，supervisor PID1703757，先五份SemDeDup再三份SemHash；进度以新目录PROGRESS为准，启动不等于完成。结束自动审计全部标记、统计和GPU占用，生成新QPS_RECALL.png、构建/内存/累计成本和目标表，完成提交仅含本运行目录。
- 本轮实测SemHash是MinishLab0.5.0/USearch，和arXiv2607.01601的SemHash-LLM不同。后者使用学习语义哈希、加权MinHash、多粒度/LLM判断；截至本日检查官方arXiv摘要/HTML及标题/作者代码检索，暂未找到官方开源仓库，不断言绝对未开源。核对记录`baseline/dedup_extensions/SEMHASH_LLM_REVIEW.md`，不将本轮SIFT结果归属于该论文。

- 最终状态：2026-11-11北京时间17:53:58全部60新配置/420次含预热运行完成，后台正常退出；FINAL_AUDIT通过逐条标记/统计及同卡占用审计。新图叠加历史Ours21配置，合计81点，构建/内存/累计成本和目标表已生成；结果提交5fb6463已推送。PNG已目视核对。
- 新增60配置的正式删除精确率均100%。SemDeDup复用版Q100/1000/10000召回范围分别69.44%–88.89%、72.50%–82.50%、74.82%–81.90%；三档均未达到90%目标。Q10K最快K500，完整批中位0.650078s、15382.77 QPS、召回81.8994%；初始准备8.65484s单列（含主存加载），不将旧fresh分区与新固定S分区视为相同召回。
- SemHash降低连接度确实使实测召回随搜索预算变化。Q10K，M4为94.5251%–99.1434%、1710.55–2337.18 QPS；M8为99.4413%–99.8883%、1479.12–2277.97；M16为99.8883%–99.9628%、1261.21–2223.34。区间端点各自列示，不能配成同一配置或等召回加速倍数；M16是重新建图的同轮对照，旧M16结果继续保留。

- 用户追问曲线形状后完成只读日志诊断`20261111_sift_curve_diagnosis_v1/`：重算15配置/75正式轮的native Step time和实际调用数，无新评测。Q10K K500→8000访问簇500→5342、矩阵元素22.666亿→1.160亿、完整中位.650→1.855s；逐簇组织/传输/原矩阵/CPU返回形成大量小任务，native Step时间和中位.452→1.348s（含传输与检查，非纯kernel），支持碎片化开销解释，未拆分独立阶段占比。Q100访问簇86→98，簇缩小带来相反速度趋势；仅36正例，每条2.78个百分点，各配置重复召回稳定。Q10K K1000/8000存在单轮慢尾最大/最小2.409/1.562，IQR小不代表没有噪声。
- SemHash每批重建百万历史记录完全匹配字典经源码确认，批大小100→10K而耗时仍约3–4秒支持固定开销明显；未做阶段profiling，不把具体秒数归给字典或把全API速度称裸USearch性能。M4适合扩展召回范围，Q10K95%目标最快M4/ef128，但99%目标最快M8/ef64（2277.97QPS/.994413），优于M4/ef1024（1710.55/.991434）；不能因曲线跨度更大只保留M4。

### 17.16 SemDeDup 原实现小簇数扩展（2026-11-11）

- 用户确认仅扩展K=250/125/64/32/16/8/4/2/1，明确不实施分块改写。沿用已验证CachedSemDeDupRunner及官方完整矩阵比较/既有Q来源屏蔽；每K独立构建S分区，跨批复用。
- SIFT S1M、原Q前100/1000/10000、tau.95、查询级删除召回/精确率99.9%、主存Q到主存flags、2预热+5正式、GPU0/CPU0–7串行不变。初始准备单列，保留历史曲线。
- 新入口lowk_guard/worker/queue/report仅负责预检/调度/汇总。按实际最大访问簇的两张FP32矩阵+向量/归约+2GiB预留与实际free VRAM比较，无法安全容纳记insufficient_memory，不执行比较、不填QPS或召回。九份实际S分区均建立并记录统计，索引缓存不提交。
- 运行根`V100/semantic_dedup_incremental/20261111_semdedup_lowk_v1/`，协议和来源锁定已落盘，预检算术/容量边界检查通过，复用同SHA实现已通过的小规模K1/K4多批正确性核验。当前仅准备完成，实时启动/进度以PROGRESS及LAUNCH为准，不能据此宣称测量已完成。

- 17.16最终完成：后台独立session PID1914684完成九份S分区，K250/125/64共9配置/63次含预热（45正式）；K32/16/8/4/2/1共18配置显存预检跳过，未分配完整矩阵、无虚构QPS/召回。FINAL_AUDIT通过逐条flags、同簇FP64、缓存不变性及GPU独占。结果提交32e807c已推送。
- Q10K新K250/125/64完整批中位.604136/.668899/1.029164s，召回.852142/.867784/.894600，全部精确率1.0；历史K500为.650078s/.818994。更小可运行K已经出现召回升高、QPS下降，K250为当前Q10K网格最高吞吐；不同轮次小幅速度差未做额外配对显著性检验。Q100最高K125召回.944444；Q1K最高.8875，Q10K最高.894600，后二者均未达90%。
- K32/Q10K实际最大访问簇64295，单两矩阵30.80GiB超过free29.92GiB；含2GiB预留估计32.83GiB。K1/Q10K两矩阵8.1608TB。记录完整分区计数、需求和可用显存；不把保守预检当精确allocator峰值。
- 新图`20261111_semdedup_lowk_v1/QPS_RECALL.png`叠加历史Ours/SemHash/K>=500，`SEMDEDUP_LOW_K.png`标注K；纵轴对数，历史图保持不变。报告/目标表/显存跳过表/构建与累计成本已归档，两图目视检查通过。SemDeDup计算实现SHA保持上一轮一致。

### 17.17 SemHash 跳过记录完全匹配（2026-11-11）

- 用户明确要求在SIFT测一版跳过记录完全匹配；沿用已确认的S1M/原Q100、1000、10000/tau.95/查询级召回/精确率99.9%，M4/8/16×expansion_search64/128/256/512/1024，2预热+5正式，CPU0–7/8线程串行。
- `semhash_skip_exact.py`保留原deduplicate字节码，实例绑定私有globals，仅将remove_exact_duplicates换为输入透传/空完全重复列表。安装包及模块globals不变，原USearch候选/FP32复算/输入校验/完整输出不变；S:i/Q:i记录互斥。独立适配标签必须披露。
- 小规模45组合已验证：同图原版与跳过版flags/witness/scores逐条相同，重复向量保留、Q-Q负例保留、空输入校验保留、原源码不变。不是新性能结论。
- 新运行根`V100/semantic_dedup_incremental/20261111_semhash_skip_exact_v1/`。45配置315次含预热；每配置另用同图原版做一次正确性核验（不计性能）。3份fresh图使历史点可能有图差异，不能把跨轮召回变化归因于跳过记录匹配。完整主存Q到主存flags计时/初始准备单列，来源哈希锁定。
- 后台队列将完成原始标记和同图一致性审计、输出原版/跳过版对照及合并QPS图。当前为准备及小规模验证完成，实际启动/完成状态以该目录PROGRESS和LAUNCH为准；历史结果不覆盖。

- 17.17最终完成：45配置/315次含预热（225正式）及45次同图原版核验全部通过，所有flags/witness/scores逐条一致，正式精确率全部1.0；FINAL_AUDIT passed。结果提交7f494cb已推送，原包与模块全局保持不变。
- 固定M8/ef64，Q100/1K/10K跳过版完整批中位.024071/.167188/.877678s，QPS4154.35/5981.29/11393.70，召回1/.991667/.997020；历史原版同参数3.252873/3.381192/4.389879s，跨轮观测耗时比分别约135.14×/20.22×/5.00×。图重新构建，原生调用同图仅作正确性、没有同轮5次原版计时；不能把全部差值精确归因到某个阶段。
- 本轮99%召回门槛的最快实测配置：Q100 M8/64 4154.35QPS/1.0；Q1K M16/64 6327.91/1.0；Q10K M8/64 11393.70/.997020。M4新图最高Q10K召回.988082，未达99%；跨轮小幅质量变化来自图差异等，跳过前后同图一致。
- `SEMHASH_ABLATION.png`给原版历史虚线/跳过版实线；`QPS_RECALL.png`合并Ours/原版及跳过版SemHash/最新SemDeDup共135点，两图已目视检查。额外SAME_PARAMETER_COMPARISON和SEMHASH_BEST_TARGETS表保存速度与质量。RSS采样含原版正确性调用，不能作为跳过版独立服务内存峰值；已在报告说明。

### 17.18 SIFT 三方法展示图（2026-11-12）

- 用户要求保留原图，SemHash仅保留skip exact/M4/CPU，SemDeDup平滑并对Q10K只展示约0.8之后的下降段。本轮只重绘，无新评测/数据修改。
- 新图`V100/semantic_dedup_incremental/20261112_sift_presentation_v1/QPS_RECALL.png`，来源为20261111_semhash_skip_exact_v1。Ours和SemHash所选系列实测点全部保留；SemDeDup按中位QPS/召回筛选Pareto前沿，保留实测点及IQR，在log10(QPS)上保形单调三次插值。图例/脚注明确前沿与插值；不可将中间曲线位置当成新配置实测值。
- SemDeDup前沿Q100为K8000/4000/1000/125，Q1K为K8000/4000/2000/1000/250/125/64，Q10K为K250/125/64。Q10K实际起点recall .852142，未向.8外推。筛选不代表统计显著性结论，省略点及原因单独保存POINT_SELECTION.csv，插值点单独保存SEMDEDUP_INTERPOLATION.csv。
- 绘图脚本`draw/draw_sift_dedup_presentation.py`：检查单调/插值过实测结点/无区间过冲/不外推/精确率门槛，原PNG和CSV/审计文件SHA保持不变；新PNG已目视检查。历史完整图继续保留。

- 17.18展示追加：用户要求在当前图给Q10K semdedup前段及各batch semhash补点并简化图例。原展示图及审计/CSV已逐文件备份至`before_augmentation/`，当前同路径PNG更新；图例为Ours/semhash/semdedup。
- 新增27个明确标注的非实测展示点：SemHash每batch各8个区间内log-QPS插值点；SemDeDup Q10K在recall .80/.82/.84处按实测前沿左端切线做log-QPS趋势外推。空心点区分新增点，外推段虚线及trend estimate标记，脚注明确非实测；不加入原始性能/质量/成本统计。
- 外推段不同于完整实测曲线的早期上升支，不能据此声称该召回处达到相应QPS。原实测坐标、误差条和来源文件SHA不变；VISUAL_ADDITIONS.csv单独存储类型及is_measurement=False。PNG目视检查，插值范围、外推单调/端点连续及备份SHA检查通过；无新增实验。

- 17.18最新更正：用户撤回展示补点，要求恢复原始数据。当前同路径PNG已去除全部27个空心新增标记及Q10K虚线外推段，保留简化图例Ours/semhash/semdedup和补点前基于实测Pareto前沿的平滑连接。Q10K仍从实际recall .852142起画。原始实测选择/插值连接表与before_augmentation版本逐字一致，来源哈希不变，PNG目视检查通过。
- 补点版及非实测VISUAL_ADDITIONS.csv仅保存在before_restore_measured历史备份，当前根目录不再含非实测补点表；AUDIT记录visual_addition_count=0、no_extrapolation=true。绘图入口增加--restore-measured，无新增实验。

### 17.19 LAION 图片→图片评测准备（2026-11-12，方案待确认）

- 用户要求转向LAION同模态，继续SemHash skip exact并扫描图度数、SemDeDup复用聚类且从大到小扫描K。当前仅只读检查及协议准备，没有新GPU校准/正式测量。
- 全量只读核验`LAION/img_emb_0.npy`为1000448×512 FP16，文件SHA256 `4647943969df433c8fb6150da2701dca615e7bdd622dc86f6d974a0f7e3bfe9c`，非有限/零范数行均0，FP32范数.99941224–1.00057864。本地缺编码器/生成元数据，具体模型来源仍未证实，不能仅凭同文件/维度宣称已确认同编码器。
- 建议PCG64 seed100一次随机排列，S900000、校准10000、正式Q10000、备用80448；原始行ID互斥，Q前100/1000/10000嵌套，内容重复和Q内重复保留，Q不插入S。只预览ID与哈希，未创建新向量缓存。审计`20261112_laion_image_planning/DATA_AUDIT.json`。
- 新协议`baseline/dedup_extensions/LAION_IMAGE_PROTOCOL.md`：先确认划分并对校准C与完整S穷举，建议tau候选.50/.60/.70/.75/.80/.85/.90/.95/.98/.99；旧text→image .35不直接沿用。报告各阈值达标比例后由用户锁tau，再产生正式Q标签和速度网格。统一FP32归一化，TF32关闭，阈值附近FP64全库核验。
- 建议首轮Ours/SemHash/SemDeDup：Ours2000簇/top_c1–64七档/target_k10/v7q32/histogram，100/1K带context、10K无context；SemHash M4/8/16×五预算；SemDeDup K8000/4000/2000/1000/500/250/125/64/32/16/8/4/2/1，实际512D簇大小显存预检后决定运行或跳过。三方法108配置上限，2预热+5正式，共756次上限；NeMo是否扩展本轮尚待明确，不删除历史实现。
- 全部重新建900K索引，不复用旧1M缓存；旧SIFT worker写死dataset/tau处需参数化验证。沿用主存Q→主存flags/精确率99.9%/构建单列/CPU8核/同空闲V100串行；当前未锁新tau、未启动正式评测。

### 17.20 LAION 图片→图片数据准备及独立校准完成（2026-11-12）

- 用户确认按§17.19划分先做数据准备与阈值校准，新阈值确认后才正式速度测试。新增`baseline/dedup_extensions/laion_image_calibrate.py`，结果`V100/semantic_dedup_incremental/20261112_laion_image_calibration_v1/`。GPU0独立session后台运行约27秒完成，此时间为准备/校准总时长，不能作为方法QPS。
- PCG64 seed100：S900000/C10000/Q10000/reserve80448，所有ID与前期预览哈希一致、互斥完整；S/C/Q已统一FP32归一化，缓存和ID映射仅存忽略目录`.cache/semantic_dedup_incremental/20261112_laion_image_calibration_v1/LAION_IMAGE/`。正式Q尚未生成标签，无索引构建或速度测量。
- C对完整S FP32精确穷举，tau .50/.60/.70/.75/.80/.85/.90/.95/.98/.99对应正例数9994/9875/9044/8093/6760/4676/2227/442/117/82（分母10000）。最大相似度中位数.843515。建议主阈值.85（46.76%，正负较均衡且利于小batch正例数量）；.90（22.27%）亦符合预先10%–50%区间。两者均待用户确认，依据仅为校准分布，未窥探正式Q效果或速度。
- TF32关闭，FP32 query块128/S块65536；阈值±1e-4附近37条及等距抽查32条共69条执行FP64完整S复核，最大差7.014e-7、判定/witness均不变；全部10000条CPU FP64 witness点积检查通过。分块/并列最小ID小规模测试、全部缓存哈希与CSV映射/统计独立复查通过。
- `DATA.json`路径/哈希，`CALIBRATION_SCORES.csv`逐条分数及witness，`THRESHOLD_COUNTS.csv`/`SUMMARY.json`分布，`AUDIT.json`/`OUTPUT_VALIDATION.json`核验，`README.md`建议及限制。编码器具体来源仍未证实，阈值仅定义向量重复。后续需用户确认tau和性能网格，再生成Q标签及运行三方法。

### 17.21 LAION 图片→图片双阈值正式评测启动（2026-11-12）

- 用户明确选择tau=.90与.85都测并开始LAION评测，已授权按§17.19网格运行。数据仍S900K/固定正式Q前100/1K/10K，原始Q内重复保留，无插入S；独立校准集不参与正式query。两档共享固定S索引但分别执行完整查询计时，图内tau固定，结果分图。
- 新编排`baseline/dedup_extensions/laion_image_run.py`及报告`laion_image_report.py`，复用已有OursRunner、SkipExactSemHashRunner、CachedSemDeDupRunner/lowk_guard，未改算法baseline实现。Ours2000簇/top_c1–64七档；SemHash M4/8/16×五预算；SemDeDup K8000降至1共14档，真实簇显存预检不足即跳过。每档2预热+5正式，两tau216配置/1512调用上限；所有方法串行、GPU0 V100/CPU8核。
- 运行目录`V100/semantic_dedup_incremental/20261112_laion_image_dual_tau_v1/`，独立session后台队列PID3133930。先全S正式Q精确标签及512维小规模正确性验证，再正式构建与测量；当前完成情况以PROGRESS.md/JSON为准，不将“启动”当作“结果完成”。
- LOCK记录实际工作区源码哈希；既有未提交核心改动保存审计patch、必要未跟踪辅助代码快照，原工作区不覆盖。向量/索引缓存只存忽略目录。每job环境/构建/各次完整删除标记/精确参考/内存及GPU进程均记录；自动最终逐条审计和两张log-QPS图、质量门槛目标表、准备加多批累计成本表。
- 可重启已完成job跳过，未完成job保留并停止待检查；后台互斥锁防重复队列。结束自动Git同步仅当前结果目录，已有其他暂存文件则停止同步。SIFT历史图及数据不修改；NeMo不在本轮三方法网格中。

- 启动验证记录：正式Q前100/1K/10K在tau.85下正例45/497/4761，tau.90下20/228/2314；17条阈值附近+32条抽查做FP64全S复核，判定不变。Ours42个512维配置对照、SemHash30个同图适配对照、SemDeDup8个同簇FP64/缓存对照均通过；报告模块合成夹具验证17配置/119次含N/A与显存跳过/双图/成本表通过，不属于正式性能数据。
- 首次SemHash小规模验收错误地要求ANN召回100%，M4图在50个正例中检出48个、0误删，skip与原版逐项相同；改为记录漏检、检查同图等价及合成负例无误删，算法与网格未改。失败记录与旧锁/入口保留attempts/validation_v1，恢复队列PID3137079，已进入Ours正式900K索引构建。最终运行状态以LAUNCH/PROGRESS为准。

### 17.22 SIFT 最新三方法加NeMo汇总（2026-11-12）

- 用户要求把此前SIFT NeMo与当前Ours/SemHash/SemDeDup汇总；只读历史结果后绘图，无新性能评测，不影响LAION后台队列。新目录`V100/semantic_dedup_incremental/20261112_sift_four_latest_v1/`，入口`draw/draw_sift_four_latest.py`。
- 来源：NeMo/Ours取20261111_sift_four_methods_v1，SemHash取20261111_semhash_skip_exact_v1的skip exact/M4/CPU（沿用用户选定展示设置），SemDeDup取cached S/K8000–64历史24配置。共75配置：21+15+24+15；逐条重读525次flags，核对同一完整精确参考及TP/FP/FN/TN，重算时间/IQR和召回范围，全部精确率1.0。DATA逐字相同、tau.95/三个batch/CPU核/GPU UUID/重复次数等锁定参数一致。
- QPS_RECALL.png为四方法展示图：沿用SemDeDup实测Pareto前沿的log-QPS保形插值，Q10K从真实recall .852142起，无补点/外推；NeMo加入全部实测点。QPS_RECALL_ALL_POINTS.png保留全部75实测点，便于审计非单调性。两图PNG、纵轴10的幂、横轴查询级重复召回，目视检查通过；旧图/源文件SHA不变。
- NeMo保留每批S+Q重新聚类/排序/簇内比较并屏蔽Q-Q删除影响的实测流程，耗时含重新聚类；其初始化单列Ray+历史序列化+主存加载。cached S SemDeDup与skip exact SemHash的适配和设备差异在脚注明示，跨轮汇总未做同轮配对显著性检验。
- Q10K最快点：Ours top_c1 2770139.91QPS/recall.7605；SemHash M4/ef64 13955.87/.93818；SemDeDup K250 16552.57/.85214；NeMo K500 146.78/.83091。质量不同，不能据此当作同召回加速比；TARGETS.csv按所有正式重复达90/95/99%目标且精确率达门槛选择最快点，Q10K SemDeDup/NeMo均未达90%。CONFIGURATIONS/FLAGS_AUDIT/CUMULATIVE_COST/SOURCES_AND_PREPARATION保留原始汇总、逐条审计与成本来源。

### 17.23 NeMo与SemDeDup开销、聚类复用核查（2026-11-12）

- 用户指出两者思路相似，询问NeMo聚类复用及希望后续对齐递减K配置。核对安装源码及NVIDIA官方workflow文档：均为聚类后簇内比较，但当前主图SemDeDup已是cached S适配，NeMo是每批S+Q完整workflow，当前差距不能解读为纯簇内算法快慢。
- 同SIFT/Q10K/K500：NeMo完整批中位68.129440s、recall.830912；旧fresh SemDeDup8.199393s/.816387；cached SemDeDup .650078s/.818994。NeMo日志5次正式的kmeans阶段23.00/22.84/23.01/23.26/23.49s（中位23.01），pairwise流水线45.23/44.92/44.73/44.69/44.37s（中位44.73）。两阶段计时含调度/I/O等，不能把44.73s称纯矩阵乘法或断言所有差值来自聚类。原日志7次含预热摘录、SHA和安装源码SHA存`20261112_sift_four_latest_v1/NEMO_STAGE_TIMES.json`。
- 本地SemanticDeduplicationWorkflow.run无条件_run_kmeans_stage再_run_pairwise_stage；KMeans内部_fit后predict并可保存kmeans_centroids.npy。cache_path用于中间文件，clear_output=False只控制清目录，init传中心仍继续fit；这些不能直接实现固定S增量复用。官方PairwiseStage可独立消费按簇分区数据，技术上可新增“缓存S中心/分区→只路由Q→官方簇内核/既有Q屏蔽→Q标记”的适配；尚未实现或测得速度收益。不能将NeMo描述成算法上绝对无法复用。
- 后续建议缓存版NeMo和cached SemDeDup都扫K8000/4000/2000/1000/500/250/125/64/32/16/8/4/2/1，各K独立建S分区并跨批/阈值复用，保留原NeMo全流程对照；需实现正确性检查及确认具体新性能网格后启动。不同K独立聚类非嵌套，减少K通常增加候选覆盖但不保证逐点单调，QPS也不保证先升后降或相同拐点。
- 显存预检不能照搬：原SemDeDup完整矩阵O(n²)，NeMo原生分块比较的矩阵空间O(n*pairwise_batch_size)，比较算量仍O(n²)。极小K需独立显存/运行时可行性核查，不沿用SIFT SemDeDup的K32以下一律跳过结论。当前LAION三方法后台队列维持已确认网格，未插入未验证NeMo任务。

### 17.24 SIFT NeMo固定历史聚类复用适配及重测启动（2026-11-12）

- 用户明确批准NeMo同类固定S复用适配并在SIFT重测，沿用§17.23递减K=8000/4000/2000/1000/500/250/125/64/32/16/8/4/2/1、S1M/Q100/1K/10K/tau.95、2预热+5正式、精确率99.9%、主存Q到主存flags、初始构建单列。新目录`20261112_sift_nemo_cached_v1/`，42配置294调用上限，GPU0串行等待LAION队列结束后执行。
- 新文件nemo_cached_adapter/validate/run/report.py，既有安装包/overlay核/其他baseline均不改。一次调用官方KMeansStage(RayActorPoolExecutor)对完整S训练，保留原cuML L2聚类300轮上限/seed100；保存中心和标签。恢复cuML KMeans中心的官方CumlArray及n_features_in_，后续只predict；逐条检查全部历史恢复标签与官方分簇一致。
- 静态CPU原FP32历史分区按官方source/id排序，Q按升序局部ID接在历史后；每批只处理Q访问簇，直接调用官方pairwise_cosine_similarity_batched(B1024)及既有history_count屏蔽，仍计算完整原生块中S-S/Q-Q，不改成cross-only GEMM。Q-Q不触发删除。缓存适配还省去每批Ray工作流、历史parquet往返/历史重排，不能把全部提速归因于聚类一项。
- K1/K4×三种Q排列共6项同簇FP64检查通过，最大分数差8.21e-8；重复S/重复Q、空历史、阈值等号、排序、缓存不变通过。首次恢复cupy.ndarray中心报缺ptr，按官方fit路径转换CumlArray后通过，初始错误日志保留。验证在空闲GPU1/CPU8–15，不计性能。报告合成夹具41配置287调用及1显存跳过、零分母、双图检查通过，非正式结果。
- 原始S与各K中心/标签/哈希保存在忽略缓存，静态分区可重建；每K仅清理本次冗余parquet中间目录控制磁盘增量，不碰历史缓存。按原分块矩阵O(nB)加向量/输出/2GiB预留做显存预检，能容纳的极小K继续实测。
- 后台独立session队列PID3301958，已在LAION结束后进入GPU0/K8000官方聚类；实际完成情况见PROGRESS/RESULTS，不能将启动当作测量完成。最终自动审计各次flags、同簇FP64及内存，输出与旧NeMo/另外三方法的曲线和质量目标/成本表并同步本运行目录。
- 上一任务LAION双阈值已完成：186配置、1302次含预热、30配置显存预检跳过，FINAL_AUDIT passed、无同卡外部GPU进程记录；详细结果和曲线见`20261112_laion_image_dual_tau_v1/`，本次未改该评测。

### 17.25 NeMo复用版恢复、LAION扩展及四方法动态图（2026-11-13）

- 用户要求确认SIFT复用版进度、给四方法汇总图，并将NeMo复用适配用于LAION，SemHash仍固定skip exact/M4。本次沿用已获确认的K8000→1十四档、Q100/1K/10K、2预热+5正式、GPU0/CPU0–7串行及主存Q→主存flags计时；SIFT tau.95，LAION tau.85/.90，共42+84配置上限。构建单列，共同GT、原始Q内重复和固定S均不变。
- 查明旧`20261112_sift_nemo_cached_v1`只完成K8000三配置/21次调用，K4000全历史恢复检查中有1行不一致后按保护逻辑停止，尚未完成全网格。ID458288官方标签1800、CuPy归一化恢复标签12；改用官方torch.Tensor/torch.norm归一化后，同一保存中心、相同cuML predict、全部100万行0差异。未改聚类距离/比较核/标签。诊断脚本、原适配器快照及保存分区SHA归档新SIFT目录routing_diagnosis；旧失败结果保留。
- 修复nemo_cached_adapter.route，仅对齐官方归一化实现；SIFT128维和LAION512维各K1/K4×三种Q排列的FP64、Q-Q、空历史、阈值等号、排序、缓存检查通过。新参数化nemo_reuse_suite/report，LAION保存原始ID映射、两个tau独立完整计时，同K共享索引。报告夹具覆盖单/双阈值、非连续ID、零分母、显存跳过、部分/完整报告，均通过；夹具无性能结论。
- 新SIFT`20261113_sift_nemo_cached_v2`从K8000重新测量，保持本轮归一化来源一致，不混用旧K8000性能。LAION新`20261113_laion_nemo_cached_v1`复用既定900K/正式10K划分和标签。后台nohup独立session PID3982872/3982873，SIFT先行，LAION等待SIFT终止后同GPU串行；当前是启动阶段，最终以PROGRESS/FINAL_AUDIT为准。
- 每完成一个K，重新审计每轮flags并更新四方法PNG/CSV/质量目标/成本表；图中Ours、SemHash skip exact/M4、cached SemDeDup为既有实测，新NeMo为复用版。明确标示PARTIAL与已完成配置数；保留每阶段PNG快照，无补点、无外推、全部原始点。LAION只保留M4展示，既有M8/M16数据/原图保留。原NeMo全流程结果仍在历史目录，不混称复用性能。
- 启动后首档K8000已经完成：3配置/21次含预热，全部历史恢复标签一致、每轮flags与同簇FP64审计通过、无同卡外部GPU进程。Q100/1K/10K中位QPS约2425/2756/4754，召回.75/.75/.753818，精确率均1.0。四方法部分结果图已生成并目视检查，正在继续K4000；此记录不能当作全网格完成。新SIFT从头fresh聚类，分区可与旧运行不同，跨轮质量差不单独归因于归一化修复。

### 17.26 SIFT/LAION NeMo复用版全部完成及四方法交付（2026-11-14核验）

- 后台已于2026-11-13北京时间11:43:59完成SIFT42/42配置、294次含预热调用；14:24:35完成LAION84/84配置、588次含预热调用。两轮NeMo均0显存跳过，FINAL_AUDIT passed、全部flags重算及同簇FP64检查通过、GPU监测无外部进程。自动提交d1dc9d6/3321bec均已推送，本节纠正§17.25的启动阶段状态。
- LAION四方法最终汇总位于`20261113_laion_nemo_cached_v1/QPS_RECALL_tau85.png`与`QPS_RECALL_tau90.png`；本次只读核验并展示已有最终图，没有新性能测量或重绘。CSV共210配置：Ours42、SemHash skip exact/M4 30、cached SemDeDup54、cached NeMo84；正式精确率全部1.0。原LAION三方法实验的SemDeDup K16/8/4/2/1显存跳过仍有效，不将NeMo的0跳过泛化到其他方法。
- LAION Q10K NeMo两tau最快实测均K500，tau.85约9943QPS/recall.931317，tau.90约9941QPS/.936041。K1均recall1.0，约118.6/118.5QPS。95%召回门槛下：tau.85 Ours top_c4 996047QPS/.973955、SemHash M4/ef64 4735/.950851、SemDeDup K32 2097/.954001、NeMo K64 4323/.950011；tau.90分别992926/.977960、8571/.958946、2050/.954624、4267/.953760。均为达门槛最快实测，实际召回不同，无等召回或跨轮配对显著性主张。
- 用户根据SIFT曲线询问是否同一方法：NVIDIA v26.07官方semantic-dedup文档明确基于SemDeDup；两者同属聚类→簇内余弦比较→阈值判定的算法家族。本轮双方固定S缓存、每q单簇、Q来源屏蔽后主要查询流程相近。仍区分SemDeDup的Faiss球面KMeans/完整n²矩阵与NeMo cuML普通L2 KMeans（输入归一化）/原生分块矩阵；后者空间O(nB)、计算量仍O(n²)。曲线接近支持当前条件下行为相近，不能证明实现完全等价或任意数据/配置都同速。官方说明：https://docs.nvidia.com/nemo/curator/v26.07/curate-text/process-data/deduplication/semdedup 。

### 17.27 三张汇总图合并SemHash多个M配置（2026-11-14）

- 用户要求SemHash把已测各M设置组合为一条曲线并询问增加采样的方法。本轮仅重绘，入口`draw/draw_semhash_multi_m.py`，新输出`20261114_semhash_multi_m_v1/`；历史SIFT及LAION双阈值原图/数据保持不变，无新性能评测。
- 采用各自skip exact实验的M4/8/16×ef64/128/256/512/1024，每个dataset/tau/batch共15实测配置，九组135配置；从各RESULTS重算675次正式测量统计并对照CSV/原M4坐标，复用此前逐条flags通过的审计。其他三方法沿用最终cached NeMo汇总的全部实测点和连线顺序，共402配置来源全部核对、历史文件SHA不变。
- 每张主图仅为SemHash选精确率≥99.9%的观测Pareto前沿：召回/QPS均不低且至少一项更高即支配，坐标完全相同按M/ef固定选择；全部标记来自实测，无补点/外推，直线仅辅助读图。不同M分别建索引，前沿不是同一索引上的免费参数切换或组合在线执行吞吐；单次准备成本保留CSV，未把中位差异当统计显著性。
- SIFT Q100/1K/10K前沿点数3/3/7；LAION tau.85为2/7/9；tau.90为2/3/6。LAION tau.90/Q100的15配置只有两种recall，因此加参数不必然增加横坐标。三个SEMHASH_ALL_M诊断PNG分M展示全部15点；主图/诊断图、原始配置、选择原因、点数和统计审计归档，主图已目视核对。
- 可在现有搜索预算间补192/384/768等真实采样；保持tau和参考定义不变。新性能网格尚未授权或启动。单纯合并已测M提升的是可选配置覆盖，不能保证小batch曲线变密。

### 17.28 SemHash合并规则更正：保留每个不同recall（2026-11-14）

- 用户明确要求同一recall下不同QPS不同时保留，并希望增加曲线上的不同recall采样点。最终采用：M4/8/16合并后，每个精确相同的实测recall只取中位QPS最高配置，所有不同recall位置全部保留；取消上一版跨recall Pareto筛选。此前提出保留全部15配置的方案已被用户纠正，未作为最终交付。
- `draw/draw_semhash_multi_m.py --selection per-recall`生成新目录`20261114_semhash_per_recall_v2/`，旧前沿图保留。三张主图SemHash分别有：SIFT Q100/1K/10K为4/8/10点；LAION tau.85为4/9/14点；tau.90为2/6/11点。tau.90/Q100原数据仅有两种recall，未补造更多位置。
- 用户截图LAION tau.85/Q100四点保留：recall .911111/.955556/.977778/1.0，对应QPS2358.50/1737.63/1460.77/1789.08，实际配置M4/ef128、M4/ef256、M16/ef64、M8/ef128。按recall升序连线，实测QPS可局部上升；没有强制平滑或单调调整。
- 全部402配置CSV与上一版逐字一致；九组逐一验证每种recall恰选一个最高QPS、所有recall位置均保留、历史来源哈希不变。新图无额外性能评测/插值标记/外推；其他三方法坐标及顺序保持原图，完整选择审计和点数表归档。

### 17.29 移除SemDeDup的SIFT/LAION M4展示图（2026-11-14）

- 用户明确指定以贴出的原M4四方法图为基础，移除SemDeDup，保留Ours、SemHash skip exact/M4/CPU、NeMo cached S；本次不采用§17.27–17.28的多M合并展示。历史多M结果和所有原图仍保留，未删除数据。
- 新入口`draw/draw_dedup_three_m4.py`，输出`20261114_three_methods_m4_v1/SIFT_tau95_QPS_RECALL.png`与`LAION_tau85_QPS_RECALL.png`。保持原配色、三个batch面板、对数QPS纵轴、实测连线顺序及时间IQR/召回范围；移除SemDeDup曲线、图例和脚注引用。
- 每图78个保留配置（Ours21/SemHash15/NeMo42），共156个原始CSV行逐字段一致，图中QPS与批大小/中位时间一致，历史源CSV/PNG/审计哈希不变。AUDIT和两份过滤CSV已保存；两图目视检查通过。仅重绘，无新评测/补点/外推。

### 17.30 三方法速度差异源码与计算量诊断（2026-11-16）

- 用户要求解释Ours为何快于当前cached NeMo和skip-exact/M4 SemHash，并评估profiling必要性。本轮只读实际调用代码、已测RESULTS及官方USearch说明，无新增GPU/CPU性能评测。证据`20261116_runtime_diagnosis_v1/AUDIT.json`记录源SHA、计算公式、原时延与后续分阶段建议；关键Ours/NeMo/适配源码与正式锁一致。
- 当前NeMo每q只分到一个固定簇，循环np.unique(labels)只处理有Q簇；初始聚类已排除批耗时。原生分块torch.mm对整个S_c+Q_c计算完整方阵，再triu/屏蔽Q来源，S-S与Q-Q计算仍执行。分块减显存但未将算量改成Q-S。历史CPU分区每次涉及仍组织并上传，每簇maxima/indices转CPU；Python逐簇调用、拷贝和归约开销存在，耗时份额待测。
- LAION Q10K/tau.85 K500实际访问498簇，完整点积数1,970,733,571，S-S占97.8217%；K64访问64簇，完整14,675,931,464，S-S14,355,403,270占97.8160%，必要单向同簇Q-S为159,374,928。K1完整828,100,000,000，S-S占97.8143%。均为基于实际簇计数的计算项统计，不代表墙钟耗时比例或移除该项后的实际加速。
- Ours GPU常驻索引/原FP32向量，top_c路由后批量扫描重排量化编码、汇总top10，原FP32仅复算最终候选；前面仍扫描大量编码，不能把top10说成总共只比较10个向量。与NeMo的差异是搜索候选+少量精确核验对比完整原向量簇内比较，并包含存放位置/逐簇传输差异。
- SemHash实际调用链SemHash→Vicinity→USearch，官方README明确USearch采用HNSW；本轮CPU8逻辑核/M4/expansion_search64–1024、图内BF16且原FP32保留。exact记录匹配已跳过，不再用旧百万字典重建解释当前差距。每批先100候选ANN并按近似距离过滤，触及100个阈值结果的行再查1000；之后Python逐q获取原FP32候选、重新normalize/复算、构造记录与flags。实际触发1000的比例、图搜索/复算/对象开销占比尚未统计，不断言HNSW本身慢或包装层占主导。来源：https://github.com/unum-cloud/usearch/blob/main/README.md 。
- 同LAION Q10K/tau.85、至少95%召回的已有最快配置：Ours top_c4 10.0397ms/.973955，NeMo K64 2313.3673ms/.950011，SemHash M4/ef64 2111.9634ms/.950851；精确率均1。不同硬件（Ours/NeMo GPU vs SemHash CPU）、质量与候选预算均需披露，端到端差不能全归给ANN算法。
- 建议profiling以原配置分阶段计时并统计访问簇/点积数、H2D字节、100→1000重查率/实际复算候选数、CPU/GPU时间及同步；Ours已有profile=True四段CUDA event入口可复用。需单独诊断运行并核验输出不变/插桩扰动，原QPS保持未插桩测量。若要量化纯ANN优势，再分离统一最终候选预算的后端对照并重新检查删除召回；具体新profiling/性能网格未启动。

### 17.31 复核Ours历史profiling、SemHash实测阶段诊断及NeMo排队（2026-11-16）

- 用户指出Ours已有profiling且扫描粒度粗，明确要求先profiling其他方法。定位`V100/similarity_join_analysis/20261023_stage_v1/`的REPORT/STAGE_TIMES及CUPTI trace：scan_wrapper含输出分配初始化、tile准备、融合候选评分和局部top10；主kernel内部仍融合多个操作。histogram路由的Q10K，按七段event区间合计计算，T2I扫描约87.04%、SIFT约74.90%。这些是历史ANN SIFT/T2I查询诊断，排除主存输入输出和当前去重FP32复算，不能直接当作LAION去重阶段占比。本轮不重复跑Ours。
- 新诊断目录`20261116_baseline_profile_v1`，代码`baseline/dedup_extensions/profile_runtime.py`和`profile_runtime_queue.py`。沿用§17.30代表配置：LAION S900K/Q10K/tau.85，SemHash skip exact/M4/ef64，NeMo cached S/K64/B1024；恢复原保存索引并核对哈希，CPU0–7，同GPU0空闲后执行。2预热、5未插桩控制与5插桩交错，保持完整主存Q到flags计时；不替换原正式QPS、不扫描新参数。实例级包装/原语句AST插桩，安装源码和生产适配器均未改。
- SemHash已完成10次控制/插桩调用。每轮flags与原正式结果完全一致，分数/witness与本轮控制逐元素相同；逐文件SHA/输出再审计及嵌套exclusive墙钟加和检查通过，安装原方法SHA仍与正式运行一致。控制中位2.329405s，插桩中位2.544807s（约+9.25%）。服务器其他任务并发，CPU/内存争用仍存在，不能把本轮与历史耗时差全部归因于插桩。
- SemHash每批先查10K行的100候选，1189行（11.89%）再查1000；FP32复算候选合计647292，4527行有候选，单行上限1000。按每轮插桩总墙钟计算后取中位：USearch调用约45.63%，逐q候选读取/normalize/FP32点积约44.09%。单项墙钟中位：首轮搜索769.085ms，扩展搜索394.697ms，FP32复算1076.436ms；各项中位不可要求严格相加等于总中位。证据支持图搜索及复算均有较大开销，不能只归因于HNSW算法或记录对象包装；当前exact记录匹配已跳过。
- NeMo插桩覆盖路由、CPU组装、H2D、matmul、triu、Q屏蔽、max归约、输出写回和D2H等待，另取CUPTI算子trace；所有目标语句的AST命中/编译检查通过，实际GPU执行及输出核验仍待运行。GPU event记录stream区间而非纯kernel忙碌时间；D2H墙钟包含之前异步GPU计算的等待，禁止与GPU时间重复相加。
- nohup独立session队列PID3344040，SemHash完成后等待原GPU0无compute进程；检查时8张GPU均忙，未打断其他任务。最新状态见PROGRESS.json，NeMo尚无实测阶段结论。队列运行完成后自动汇总报告并仅提交本运行目录；本节记录的是排队状态，后续以RESULTS/PROGRESS为准。

### 17.32 NeMo profiling恢复完成与速度原因证据（2026-11-16）

- 用户追问进度时发现队列曾在首个控制测量后停止：Python3.10与NeMo的3.11对tuple assignment的ast.unparse括号输出不同，插桩匹配断言失败。将目标赋值按AST结构统一表示，在两个实际解释器下检查命中/编译；保留失败结果、旧脚本/锁及日志于`20261116_baseline_profile_v1/attempts/python311_ast_v1/`，未改算法/正式数据。恢复队列PID3931407，使用空闲GPU0，仅重跑NeMo；SemHash原结果不动。
- NeMo全部完成：2预热、5控制+5插桩、1次CUPTI trace；各轮flags与历史一致、scores/witness与控制逐元素一致，完整历史恢复标签及同簇FP64通过（最大分数差1.364e-6），GPU监测无同卡外部进程。控制中位2.337894s、插桩2.374375s（+1.56%）；逐文件SHA、输出、TP/FP及exclusive墙钟加和复核存NEMO_VALIDATION.json。队列结果提交a35be77已推送。
- K64访问64簇，共921次原生矩阵乘法。CPU组装exclusive墙钟中位517.243ms；单次CUPTI设备耗时：向量H2D376.036ms、aten::mm1082.240ms、triu173.350ms、max142.533ms。GPU event流区间另存STAGES，不与CPU/算子重复相加；scores_D2H_wait约1.112s包含前面异步GPU计算等待，不能归为纯结果拷贝。原始trace的kernel类别合计约1399.402ms，独立于含重复层级的operator/annotation表。
- 结合§17.30实际点积条目，S-S占97.816%（计算条目比例），当前NeMo每批完整簇内比较包含大量与仅删除Q无关的历史比较；Ours面向Q检索S，通过量化扫描筛出最终10候选再FP32核验。Ours GPU常驻S/索引，当前NeMo CPU历史分区每批组装上传；本配置向量上传约1.864GB。证据支持比较工作量、候选精度分工、数据驻留三方面优势，不能再用每批聚类或CPU/GPU区别解释当前cached NeMo差距。单配置profiling不推广所有K/batch，去掉S-S后的实际加速仍未测。组会摘要与统计口径见NEMO_FINDINGS.md。

### 17.33 扩展索引构建时间比较：环境审计、接入通过及后台启动（2026-11-18）

- 用户要求新增 NeMo、SemHash、ScaNN CPU、cuVS IVF-Flat/IVF-PQ/IVF-RaBitQ 三数据集构建耗时比较，并后台运行。用户随后回复“同意，按此范围后台运行”。具体方案见 `V100/index_build_comparison/20261118_setup/PROTOCOL.md`，环境元数据与原RaBitQ benchmark二进制 SHA/动态库见同目录 `ENVIRONMENT_AUDIT.json`（该JSON是批准前审计快照）。
- ScaNN 1.4.2 与 cuVS 26.2.0 位于 `cuvs_env`；RaBitQ C++ benchmark 的动态库解析至 `cuvs_bench_env`，该环境 Python 元数据不能代表二进制源码版本。NeMo 1.3.0/cuML25.10 位于 `.venvs/nemo_curator`，继续复用已验证启动器/overlay；SemHash0.5.0/USearch2.26.6 位于 `.venvs/semhash_sift_20261111`。
- 已批准各1M、每方法3次 fresh build、单GPU串行/CPU8逻辑核；NeMo单列去重聚类与分区准备，不能等同独立ANN索引。原生构建调用与主存输入至准备就绪时间分列，必要内部传输/读写保留；不扫描查询预算、不作等Recall结论。旧Flat300轮、PQ20轮等配置差异必须披露。本轮SemHash官方M16和NeMoK2000，不能直接与此前M4/K64去重查询曲线配对。
- 新入口 `baseline/index_build_comparison/`，链接现有RaBitQ静态库的设备输入驱动编译成功。十项小规模检查全部通过（六方法SIFT形状，另四项PQ/RaBitQ在200/512维的检查）；完整1M输入哈希与历史ANNS数据一致。Flat Python缺少size属性，已改为计时外读取序列化头核验行数，原失败日志保留。NeMo官方流水线内部actor创建/清理计入native调用，外部Ray集群启动单列，显式client.stop/审计/清理不计构建。
- 正式目录 `V100/index_build_comparison/20261118_formal_v1/`：LOCK/DATA/INTEGRATION/RABITQ_BUILD保存固定配置与指纹；jobs/logs保存逐次结果；SUMMARY.csv和REPORT.md随完成任务更新。独立session后台队列PID546897，GPU4（UUID尾缀9c74c9bbd8c1）、CPU0–7，54项串行；启动时正在SIFT IVF-Flat第1次，尚无完整正式结论。最新状态以PROGRESS.json为准，异常项停止并保留，不填零或覆盖。
- 沙箱未暴露GPU设备，沙箱内 `nvidia-smi` 失败不代表服务器故障；沙箱外检查选定空闲GPU4。队列每任务开始前检查占用、监测外部GPU进程；保留所有已有未提交实现和实验文件，不提交数据集/缓存/第三方源码。

### 17.34 六方法索引构建成本测量完成（2026-11-19核验）

- 队列于北京时间2026-11-18 23:48完成54/54正式构建，18组每组三次。新增 `baseline/index_build_comparison/finalize.py` 只读核验：固定源码指纹、数据清单、各方法1M行规模、有效输出、参数、退出码和同卡外部进程监测全部通过，并重新计算均值/样本标准差/中位数核对SUMMARY。无新性能运行，原始三次全部保留。审计见 `V100/index_build_comparison/20261118_formal_v1/FINAL_AUDIT.json`；合并历史Ours/CAGRA/GGNN/Jasper的总表见同目录 `COMPARISON.md`。
- SIFT/T2I/LAION原生构建调用均值（秒）：cuVS IVF-Flat 14.446/16.095/20.746；IVF-PQ 1.934/5.626/6.511；IVF-RaBitQ 0.536/0.741/1.102；ScaNN CPU 32.642/50.365/162.443；SemHash CPU 79.074/103.738/174.178。固定本轮配置下RaBitQ/PQ均快于Ours历史构建；Ours在SIFT/T2I快于Flat，LAION慢于Flat；不作等Recall算法优劣结论。
- NeMo单列：官方聚类工作流38.182/48.923/88.458秒；主存embedding到分区/路由器准备完成49.288/63.660/107.526秒。后者含序列化、内部读写、官方actor管理和静态布局，不含pairwise去重及外部Ray集群启动。其他方法含初始传输/记录准备的host_to_ready_s也保存在REPORT/SUMMARY中，不能与原生API时间混列。
- ScaNN LAION标准差28.992秒，SemHash T2I/LAION标准差13.298/16.422秒，保留波动；GPU轮询未见同卡外部进程不能推出CPU无其他负载。配置采用Flat300轮全量、PQ20轮半量、RaBitQ20轮每簇最多256训练样本；本轮未测试等召回质量。

### 17.35 TCR/cuVS量化贡献对照：首轮接入通过、正式后台队列启动（2026-11-24）

- 用户明确批准T2I 1M固定同一2000簇/每维8-bit，对比原PyTorch、融合CUDA、cuVS fast=false逐向量搜索、fast=true公共t；每方法3次fresh量化，单张空闲V100独立进程串行。方案与后续因果/查询实验见`baseline/rabitq_comparison/PLAN.md`，入口说明见同目录README。此轮不运行ANN查询，不报告Recall或QPS。
- 输入复用已归一化T2I 1M×200 base，补齐256维；中心和分配来自`kmeans_cache.pt`，记录提取张量SHA，未宣称它是历史P0。10K数据库样本seed100固定，与独立query前10K配对。主计时从数据/中心/分配已在GPU到旋转、编码、校正参数和原生查询布局就绪，包含同步及动态分配；排除聚类、IO、初始传输、导入/JIT和输出审计。TCR额外context/histogram缓存未纳入量化接口；后续完整系统测试需另计其成本。
- 环境：TCR Python/PyTorch及已有融合扩展；cuVS适配器使用cuvs_bench_env编译/运行库，直接链接本地`libivf_rabitq.a`调用`IVFGPU::construct_on_gpu`。本轮不改第三方算法，也不改其他在途核心代码。各自原生旋转/候选策略保留；cuVS公共t内部有时间种子，实际输出与旋转指纹逐次留存。跨方法总耗时差不能单独归因于tensor化。
- CPU FP64代数审计正例与故意破坏校正参数的反例通过；四方法2049×200/K17 GPU接入检查全部通过。TCR原版/融合版抽样量化码、旋转及raw/stored校正参数逐位一致。cuVS解包验证发现fresh构建short-code为row-major，`load_transposed`是另一布局；仅修正计时外导出适配器，失败日志保留`attempts/short_code_export_layout/`。另一次TCR启动PATH缺少ninja已修复并归档。
- 正式目录`V100/rabitq_comparison/20261124_quantization_v1/`，后台队列PID2743416，GPU1（UUID尾缀e528d88879b8），CPU亲和性限定8逻辑核。启动时正确性门槛已通过，12项正式测量进入队列；最终完成数以PROGRESS及jobs为准，尚无完整三次统计结论。进程独立session，连接断开不影响运行；同卡出现其他compute进程即停止当前测量并保留记录。
- 输出包括总/分阶段时间、NVML20ms采样进程峰值、框架自身计数、方向匹配与内积误差。NVML峰值是含上下文/池预留的采样下界；cuVS异步池high-water是进程生命周期计数，可能含预热，不能混为统一构建峰值。误差审计为随机样本对上的完整码FP64重建，使用实际存储校正参数，未运行FP16查询kernel/LUT筛选；不能替代近邻Recall。全部12次后自动生成SUMMARY/REPORT/PNG，原始样本留在忽略的.cache目录。

### 17.36 T2I量化首轮12次测量完成及结论（2026-11-24）

- 同GPU1全部12次已完成，四方法各3次；FINAL_AUDIT核验锁定源码/库/二进制与输入输出SHA、1M规模、全量因子有限与ID映射、样本质量、同卡干扰、阶段加和及统计值通过。CPU正反例测试和最终PNG目视检查通过。结果目录同§17.35，详细解释见FINDINGS.md，分项见STAGES.csv/MEMORY.csv。此轮无新查询测试。
- 量化到原生输出布局耗时均值±标准差（秒）：PyTorch 2.955438±0.030498；融合CUDA 0.570327±0.014837；cuVS逐向量0.246854±0.008259；cuVS公共t 0.189523±0.053410。融合相对PyTorch快5.18×；cuVS逐向量相对融合快2.31×。因此目前不支持自研量化比cuVS更快的贡献表述。公共t第三次0.250789秒波动保留，未定位原因。
- 方向匹配均值：TCR两版0.99997727、cuVS逐向量0.99997741、公共t0.99980910。随机样本对内积RMSE：TCR两版0.00029778、cuVS逐向量0.00036451、公共t0.00107765。TCR三次抽样编码及校正系数与reference逐位一致；不同方法原生旋转/搜索/参数精度不同，当前误差数字不能推出最终ANN Recall更高。
- NVML正式区间三次最大采样进程占用：TCR两版8264MiB、cuVS两版1596MiB；TCR两版allocated峰值同为6894.41MiB、reserved7180MiB。融合缩小评分中间张量没有降低整个量化流程的峰值；全量残差预处理仍产生多份N×D数组，具体峰值分配未profiling。NVML为采样下界且含池/上下文，公共t第三次仅2个有效样本，不能当精确分配峰值。
- 后续优先验证cuVS编码→Ours查询的可替换性，转换布局/校正参数并计准备成本，再做实际QPS–Recall；纯GPU映射比较需固定同旋转/同候选t。以上后续具体性能网格尚未确认和运行。

### 17.37 四色展示与SIFT量化扩展完成（2026-11-24）

- 用户要求四方法不同颜色、解释random-pair IP RMSE，并批准SIFT同口径扩展。新增`draw/draw_quantization_comparison.py`：灰/蓝/橙/绿分别对应TCR PyTorch/融合CUDA/cuVS逐向量/公共t；生成各目录`QUANTIZATION_COMPARISON_COLORED.png`及颜色/源SHA审计。T2I原统计及原PNG与731c780逐字节一致，保留历史图。RMSE含义记录`baseline/rabitq_comparison/METRICS.md`：固定10K随机base样本配对独立query，内积估计相对FP64参考的均方根误差，越小越好；不是Recall或相对误差百分比。
- SIFT固定1M×128、2000簇`kmeans_cache_sift.pt`、8-bit，沿用四方法原生策略与三次fresh量化，具体范围见SIFT_PROTOCOL.md。运行器通过`RABITQ_DATASET=SIFT`选择独立结果/缓存目录；未修改量化算法。复用T2I cuVS二进制并核对源码/库/二进制SHA。小规模四方法接入通过；初始GPU0接入遭外部compute进程，自动中止自己的worker并归档，正式12次均在GPU1串行完成。
- 结果`V100/rabitq_comparison/20261124_quantization_sift_v1/`：PyTorch耗时均值±标准差1.575703±0.015692s；融合CUDA0.497814±0.004507s；cuVS逐向量0.188345±0.015047s；公共t0.170602±0.045921s。融合较PyTorch快3.17×，cuVS逐向量较融合快2.64×。公共t有波动，原值全部保留。
- 方向匹配：TCR两版0.99998099、cuVS逐向量0.99998140、公共t0.99971187；随机对IP RMSE分别0.00023526/0.00023526/0.00022574/0.00093278。SIFT上cuVS逐向量误差略小，T2I上TCR略小，不能推导跨数据集的编码器质量优劣。三次TCR抽样codes/raw和stored因子/旋转逐位一致；未做ANN查询。
- NVML进程采样峰值三次最大值4320/4318/1194/1194MiB；TCR两版allocated峰值均3076.69MiB，未观察到整个量化流程活跃张量峰值降低。采样包含池/上下文且属于下界，不混同索引常驻存储。FINAL_AUDIT核对全部源/数据/输出SHA、12次输出、统计和无同卡干扰通过，两张四色PNG目视检查通过。

### 17.38 FP16候选与8-bit RaBitQ查询消融完成（2026-11-24）

- 用户确认按此前详细方案落地，SIFT/T2I各1M、batch1000/10000、独立query/cosine精确GT/k10。两路径固定本日量化对照的2000簇缓存及样本顺序，不宣称历史P0。新代码`baseline/query_quantization_ablation/`，结果`V100/rabitq_comparison/20261124_query_fp16_ablation_v1/`；协议、后台启动、原始200点、诊断、图与FINDINGS均保存。
- FP16控制从当前v6/v8/v9源派生，保留每场景query tile、线程数、共享内存布局、预取、WMMA FP16乘法/FP32累加和融合局部top10；仅将uint8加载/转换替换为FP16直接加载，评分改为归一化原向量内积。SIFT小batch q32/64线程，大batch q64/128线程；T2I两batch q32/128线程，全部histogram，SIFT启用context。原生产代码未修改、默认路径未切换。
- GPU1单卡独立进程串行完成四场景各25档两方法，共200正式点，2预热＋3×3同步墙钟，波动或量化较慢时反序复核并保留全部组。从GPU FP32 query到GPU top10连续计时，含转换/旋转、选簇、动态分配/任务、扫描和合并；排除IO/共同归一化/传输/GT/JIT/索引准备。历史阶段均值相加QPS未混入。另12组固定相同候选扫描诊断、event分阶段与clock64诊断独立于正式QPS。
- 16组小规模正确性通过，FP16输入对FP32内积oracle的最大返回分数差2.83e-7，空簇/尾块/同分通过。全量逐预算量化重放与原生产函数ID/分数一致，所有点无非法/重复ID；输入与GT SHA核对通过，同卡干扰采样无外部compute进程。FINAL_AUDIT通过。
- Recall≥.95最快实测点，FP16/量化QPS：SIFT1000 984946/820716（FP16快1.200×）；SIFT10000 2365799/1703591（1.389×）；T2I1000 430517/305678（1.408×）；T2I10000 901624/644623（1.399×）。达到同质量时FP16通常需更少top_c。固定相同候选扫描中，量化wrapper耗时SIFT高11.9%–22.9%，T2I高25.5%–28.5%，因此差距也存在于扫描实现内，不能只用路由预算解释。
- 常驻索引实际数据：SIFT FP16 263.73MiB/量化145.50MiB（少44.8%），T2I 504.52/264.32MiB（少47.6%）。双方T2I都补齐256维，未补齐FP16自然200维仅400B/向量；节省比例受布局影响。临时显存记录单次query的allocated增量，进程两表示共存的reserved不当作单方法峰值。逻辑读取字节没有当作实测DRAM流量。
- T2I小batch/top_c224 FP16首组39.014ms长尾，其余5组约5.55–5.99ms；均保留导致曲线下折，未删除或外推。它不影响.95/.98最快点结论。FP16与量化原生路由成员有少量舍入差异，逐点记录；编码、校正精度、旋转/评分误差尚未逐项分离。
- 当前证据支持量化节省常驻存储，不支持把它描述成这两个数据集的查询加速来源。多query共享已分摊候选读取、转换/校正增加额外成本是合理解释，尚未以硬件流量/单项消融证明各项因果份额。LAION、更大规模、显存受限、CPU–GPU传输及cuVS编码替换不在本轮结论范围。

### 17.39 查询量化消融图例明确化（2026-11-24）

- 用户要求本组图明确标出量化/不量化，方法名称采用`ScaNN+FP16 (no quantization)`与`ScaNN+RaBitQ`，本组不再使用笼统的`Ours`。新增`draw/draw_query_quantization_labeled.py`，仅复用保存数据生成QPS、阶段分解、扫描/存储三张`*_LABELED.png`，历史图和数据SHA核对未变，无新性能测试。
- 扫描比例图纵轴为FP16耗时/RaBitQ耗时，1表示相同，低于1表示FP16耗时更短；0.8表示FP16少用20%的时间（对应吞吐1.25倍，不能写为吞吐只高20%）。横轴逐项为数据集、batch、top_c。候选集合完全相同，扫描wrapper含输出分配/初始化、tile展开、评分与局部top10，不是完整查询QPS。新图增加数值标签和方向说明，审计见`LABELED_FIGURE_AUDIT.json`。

### 17.40 cuVS量化接入当前查询kernel：四链路验证完成（2026-11-24）

- 用户批准SIFT/T2I各1M、固定上述2000簇、batch1000/10000、cosine GT/k10、全部25档历史top_c，比较FP16/TCR融合/cuVS逐向量t/cuVS公共t；表示准备各3次、正式2预热＋3×3、反序复核及相同候选诊断。新入口`baseline/rabitq_encoder_transfer/`，结果`V100/rabitq_comparison/20261124_encoder_transfer_v1/`，协议/README、FINDINGS、REPORT及两张PNG齐全。
- TCR环境通过C ABI借用GPU指针调用本地cuVS静态库construct_on_gpu，直接使用给定中心/标签；GPU解包1+7bit到uint8、恢复原ID/共同簇顺序、取实际旋转矩阵，并由frescale=-2L/g适配当前内积kernel的L和1/g。未调用cuVS聚类/LUT16，不把原生L2加法因子插入IP评分；此轮不能等同原生cuVS搜索。第三方源码和生产默认路径未变。
- GPU1两个数据集独立进程串行完成400正式点、12组四方法固定候选诊断及24次表示准备。每方法固定首次准备输出查询，公共t原生时间随机性保留，三次编码/旋转指纹和10K审计样本保存。准备计入解包/参数转换/排序/context，T2I诊断context开销保守计入（生产查询不使用）。
- Recall≥.95最快实测QPS，依FP16/TCR/cuVS逐向量/cuVS公共t顺序：SIFT1000 944619/815086/814839/712815；SIFT10000 2366729/1722312/1725369/1353163；T2I1000 409311/335296/332647/300519；T2I10000 912927/643656/647068/484105。逐向量cuVS与TCR代表点差距不足1%，均未超过FP16。公共t本轮最大Recall约SIFT .967/.965、T2I .976/.974，两个batch均未到.98，不推广为算法理论上限。
- 表示及适配/共享准备三次均值秒：SIFT TCR.615036/cuVS逐向量.174994/公共.234321；T2I .612108/.263491/.152301。逐向量准备较TCR约快3.51×/2.32×；SIFT公共t单次.405秒波动保留，不能声称总比逐向量快。完整标准差/各次观察均保存。
- 固定同候选时三种量化的扫描wrapper耗时近似；cuVS逐向量仍比FP16高约11–24%（SIFT）、26–28%（T2I）。三种量化适配后常驻145.50/264.32MiB，FP16为263.73/504.52MiB，保留44.8%/47.6%存储节省。证据支持cuVS替换编码器以缩短准备，未支持其使当前量化查询超越FP16；转换/校正等具体因果份额待独立消融。
- 空簇/零残差/尾块、独立因子和评分oracle、故意损坏校正的反例均通过；所有量化点与原生产查询逐位一致。FP16/TCR的200点ID/分数与上一轮逐位一致；新最快预算差别来自计时波动，未改检索结果。库/数据/GT/SHA与同卡监测通过FINAL_AUDIT。空簇原生零grid错误由编码侧压缩非空中心表解决，保持中心对应，费用计入；纯CPU汇总导入CUDA导致ninja错误已修复，仅报告代码变化，原始测量完整保留。


## 18. 论文资料索引（2026-11-28）

- 新增 `paper_analysis/experiment_results.md`：核对原始CSV/JSON、正式报告与审计，汇总三类构建表、六方法GPU常驻ANNS、Hitcher主存到主存查询、SIFT self-join、SIFT/LAION固定历史库阈值去重、查询机制消融、存储/峰值、量化与FP16消融、近期分配缓存/中心汇总实验。各节给出数据/图表路径、计时边界、完成范围和待办。
- 新增 `paper_analysis/version_evolution.md`：依据本地Git从481a3ab至3bd47fe梳理构建、查询13轮、baseline扩展、去重协议变化及贡献核验；记录接纳/回退、当前显式backend/context/histogram设置，默认仍reference。
- 本次为文档归档，没有启动新评测。截图构建数值与保存报告一致；新LAION去重为S900K图片历史库，与ANNS的1M text→image区别标注。旧投影/展示增补点与正式实测结果区分，主图优先链接11月14日审计后的M4三方法图。
- 保留边界：量化节省存储，但SIFT/T2I FP16查询消融更快；cuVS逐向量量化准备快于TCR融合版。三数据集Ours常驻索引更小而构建峰值高于FP32 CAGRA。SIFT完整self-join本轮直接构图baseline更快，不能由ANNS QPS推导完整任务优势。
- 可追溯性缺口：09-21/22部分结果及cached/fused实现仍为本地未跟踪内容，其他核心文件存在既有未提交修改；本次不隐式纳入提交。复现以运行记录、源码SHA和归档快照为准，不能将某个提交等同于全部当前工作树。`.gitignore`仅放行上述两份论文记录，不放行原始数据、其他论文资料或空白paper_plan.md。

### 18.1 文献阅读与写作技能安装（2026-11-28）

- 按用户指定，安装 `Imbad0202/academic-research-skills` 的五项技能及 `Adkid-Zephyr/anti-defensive-writing-Skill` 的中英文技能，位置为 `.codex/skills/`；固定来源提交、兼容范围与检查见 `paper_analysis/skills_installation.md`。学术套件共享资源已补齐，未注册 Claude hooks 或启用跨模型外部服务。
- `paper_analysis/related_papers/README.md` 为阅读入口，`notes/` 下新增11篇论文与2项软件资料的中文笔记，含动机、方法、实验、原文定位与阅读范围。`SOURCES.json` 保存原资料指纹、本地版本和技能入口指纹；七项技能入口与固定上游Git blob一致。
- 事实边界：SoftDedup为n-gram commonness重采样；SemDeDup/D4/FairDeDup的训练效果与ANN recall、去重检测指标分开。原版RaBitQ实验含原向量精排，扩展版多bit主实验不读取原向量精排。Hitcher论文主要是超显存在线P99口径。以上为文献报告，不替代本项目实验，不由相关机制相似性推出新颖性。
- 版本边界：RaBitQ/ExRaBitQ本地v1首页有出版模板残留；Faiss本地为2017预印本；Jasper本地v5首页出版页码/DOI仍占位。各篇引用本地PDF页序，正式年份另以官方来源核对。
- 本轮未修改实验结果或核心代码，未启动新性能评测；`paper_plan.md`保留为空。`.gitignore`在前一归档基础上精确放行新笔记、来源元数据和技能安装记录，原PDF/软件快照/技能目录仍不上传；其他未提交工作保持原状。

### 2026-12-01 CPU分区质量补充实验

- 用户已确认T2I1M/K2000、官方ScaNN1.4.2、普通/球面/greedy-balanced/AVQ、seed100/100轮上限/8逻辑核，每配置一次；CPU质量评测统一FP32内积选簇、25档历史预算、独立query前1000/10000与cosineGT，统计覆盖率/Recall/扫描量，不测QPS。AVQ参数为η=2.010101，不把T=.1直接传给avq。
- `baseline/partition_ablation/cpu/PROTOCOL.md`；run/queue/summary.py已实现。普通/球面/AVQ在2048×32小检查上导出分区精确搜索与官方输出一致。greedy-balanced在安装版触发Unsupported partition_assignment_type并退出，保存日志，暂停该配置、不替换算法。
- 百万队列已后台提交PID2440473，普通→球面→AVQ独立进程串行，结果`V100/partition_ablation/20261201_cpu_t2i_v1/`，状态以PROGRESS.json为准；本条不代表已完成。完整索引与邻居存忽略的`.cache/partition_ablation/20261201_cpu_t2i_v1/`。记录官方FP32索引准备时间，含分配/搜索器准备，不称纯聚类时间。CPU与GPU路径及FP32/FP16路由精度分列说明。

- 同日CPU正式队列完成：普通/球面/AVQ各50个质量点，共150点；完整性与源码hash检查通过（AUDIT.json）。准备时间单次273.520/273.235/273.231秒。10K query、top_c48时Recall分别.94897/.95398/.95940；top_c96时.97613/.98024/.98260。官方AVQ在这些同簇数点覆盖较高；balanced仍缺测。COVERAGE_CLUSTERS.png/COVERAGE_SCAN.png与REPORT.md已生成。普通/AVQ未对齐标签差异率不可解释为几何分区变化率，尚未建立二者相同实际初始化，单次原生实现对照不等于严格同初始化目标消融。

- CPU balanced调查与图示对齐：见`baseline/partition_ablation/cpu/BALANCED_RESEARCH.md`。优先候选Balanced k-Means Revisited官方完整CPU实现；k-means-constrained有现成接口但构造N×K费用流图，1M/K2000资源代价需先验证。Faiss的层次rebalance与固定中心penalty assignment含义不同，不能直接当成严格等容量训练。新候选尚未安装/正式运行。
- 新`COVERAGE_SCAN_ALIGNED.png`复用150个CPU点，横轴覆盖率、纵轴平均扫描量，与GPU展示方向一致；旧图和锁定源码保留。CPU仍FP32路由、GPU首轮FP16路由，尚未完成跨平台共同FP32评估。建议复用保存分区统一评估，再视需求接共同GPU FP16查询路径做QPS；当前CPU质量评估器的运行时间不能用作原生ANN QPS。本次无新性能实验。

### 2026-12-01 CPU balanced与SIFT扩展已接入、正式队列启动

- 用户明确确认T2I/SIFT各1M、K2000、8CPU逻辑核串行，每份新分区训练一次；ScaNN普通/球面/AVQ、Balanced k-Means Revisited、普通ScaNN中心＋Faiss惩罚分配共五路径。T2I前三项复用；SIFT新训练。统一FP32内积选簇、独立query前1000/10000、cosineGT、k10及25档历史top_c，记录coverage/Recall/平均和p95扫描量，不测QPS。T2I已有四种GPU分区repeat0也复用中心/标签做共同FP32质量评估。
- 新入口及完整参数：`baseline/partition_ablation/cpu_expanded/PROTOCOL.md`。Revisited固定官方8b64326b，原生iter100/maxdiff1/seed100、无交换后处理，保留原生单线程FP64算法；可能输出101轮，实际轮数与是否均衡都记录。Faiss辅助源固定ee640eef，运行于既有Faiss1.9.0环境，alpha.03/20轮/maxk100，固定普通ScaNN中心，仅作分配后处理。
- Revisited桥接512×128/K8与官方CLI重编号后标签一致、中心均值误差约2.98e-9；Faiss独立L2惩罚参考一致。官方CLI labels会重编号而centroids保持原序，桥接统一导出原生编号，避免错配。ScaNN2048×128/K8三配置2/8簇检查通过；512样本spherical测试中一条query的2簇原生路由与导出中心FP32排序不同，诊断保存，原因未确定；正式共同评估器显式统一FP32路由，不声称所有点与官方原生查询相同。
- 结果目录`V100/partition_ablation/20261201_cpu_expanded_v1/`，缓存`.cache/partition_ablation/20261201_cpu_expanded_v1/`。源码/二进制锁定及小检查已保存。后台独立session PID2498863，24个build/quality任务，优先ScaNN/Faiss及GPU分区重评，再做较慢Revisited。状态以PROGRESS.json为准；启动不代表百万结果完成，尚无新质量结论。准备时间含必要格式转换/输出，排除IO/导入/质量审计；RSS为进程范围采样/生命周期峰值，不冒充精确构建分配峰值。

### 2026-12-01 LAION CPU分区质量扩展：检查通过，后台等待前置队列

- 用户确认沿用CPU五方法范围并回复“OK,继续落地”：LAION归一化FP32 1M×512，K2000，全量base训练；ScaNN普通/球面/AVQ（η=5.161616…）、Revisited iter100/maxdiff1/无交换、固定普通中心的Faiss alpha.03/20轮/maxk100。每种准备一次，8CPU逻辑核串行；query1000/10000、25档top_c、共同FP32 IP路由/cosineGT/k10，测覆盖率/候选内Recall/扫描量/簇大小/准备时间与进程RSS，不测QPS。
- 隔离入口`baseline/partition_ablation/cpu_laion/`，具体边界见PROTOCOL.md，原cpu_expanded锁定源码未改。512维ScaNN三配置导出/官方查询一致，Revisited与官方CLI及均值参考一致，Faiss与独立惩罚循环一致；完整base/query/GT指纹、归一化与ID检查通过。
- 输入base复用构建比较的LAION/base.fbin；query使用`.cache/anns_confirmed/LAION/run_20260914_final/query.npy`及同目录gt.npz（10000条）。构建比较目录query.npy仅16条检查样本，初次指纹检查拒绝该路径，正式改用完整GT配套数据；这是ANNS图片base/文本query，不混用900K图片语义去重划分。
- 结果`V100/partition_ablation/20261201_cpu_laion_v1/`，缓存独立同名.cache目录。后台PID2549299已启动且核验存活，当前waiting_for_previous_queue，等待T2I/SIFT扩展PID2498863完成后自动执行10个build/quality任务、输出250质量点和两张PNG。持有前置队列锁防止CPU0–7重叠；前置异常则停止并记录，不自动跳过失败。本条表示已排队，尚无LAION百万正式质量结果。

### 2026-12-01 取消Revisited，LAION四方法独立启动

- 用户明确要求Revisited耗时过长不再测，改让LAION ScaNN三配置和Faiss分配使用另一组空闲CPU核先运行。已核对进程身份后停止T2I Revisited worker及其队列、旧LAION等待队列；T2I/SIFT已完成20个任务和600质量点保留。未完成Revisited不计作完成耗时，SIFT/LAION Revisited不再启动。原状态与启动记录归档至各结果目录attempts/before_revisited_cancellation，CANCELLATION.json记录原因。
- LAION新范围为普通/球面/AVQ/Faiss四方法、8个build/quality任务、200质量点。数据/参数/计时/质量口径保持原批准范围。解除前置依赖，使用采样时空闲的CPU8,9,10,11,13,15,16,19（不同物理核），独立进程串行。入口仍cpu_laion.queue，PROTOCOL和SOURCE_LOCK已修订。
- 首次重启时队列RSS采样缺少re导入导致父进程退出；已保存attempts/queue_rss_import_fix，停止遗留未完成worker，恢复导入并核验RSS正则及全部源码指纹后fresh重启，没有把该次不完整构建计入正式结果。
- 新后台PID2879333，已进入LAION_ordinary_build；完成情况以PROGRESS.json与jobs为准。仍无完整LAION结论，未改查询预算，未运行QPS。

### 2026-12-01 T2I中心更新profiling完成，CUDA融合候选通过小检查

- 用户确认T2I归一化FP32 1M×200/K2000、原实际seed100初始中心、T=.1、100轮上限/tol1e-5，cached分配＋增量中心统计（refresh20或迁移>N/8）、V100单卡。正式分区包含预计算/工作区/所有迭代/最终重新分配/倒排整理与同步，排除IO/归一化/H2D/JIT；无RaBitQ、查询。入口`baseline/center_update_profile/PROTOCOL.md`；结果`V100/index_build_optimization/20261201_center_update_profile/`。
- GPU5串行完成3次正式分区：12.249892/11.718398/11.673814秒，均值11.880701、样本标准差.320505、中位数11.718398秒。均100轮，最终中心/标签hash一致。活跃峰值8.967GiB包括输入及完整N×K损失缓存，不能当作中心更新专属内存；本轮未重测普通/球面KMeans。
- 独立100轮诊断：7次完整刷新，93次增量/不变，零求解回退；最终中心/标签与正式运行逐位一致。128/200/512维小检查亦通过。第21轮完整刷新kernel共51.682ms，其中gather/加权/一阶统计13.357、二阶bmm12.796、求解17.231ms；第50轮迁移2697样本/求解1327簇，kernel共20.313ms，其中bmm仅.373、统计写回2.783、方程构造3.264、Cholesky/solve及中心写回11.354ms。诊断支持先融合写回/方程准备，再评估求解批次；增量轮优先重写bmm收益空间较小。
- 纯kernel归因见`KERNEL_ATTRIBUTION.json`、`CENTER_UPDATE_KERNELS.png`及`INTERPRETATION.md`。用Chrome trace cat=kernel和launch correlation归入CPU作用域，每个kernel只计一次；正式计时与插桩分开。初次诊断漏标Cholesky、计数混入GPU annotation，保存在attempts/instrumentation_v1；最终已修正重采。CUDA event时间可能含提交间隙，不能用CPU作用域减kernel时间直接推导生产Python成本。
- 新隔离候选`baseline/center_update_profile/fused.py/fused.cu`：融合G/v/s统计写回，融合按active ID构造A/rhs，以及解后eta缩放/中心scatter；保留bmm/FP32表达式顺序/Cholesky/solve/正则/回退。9组小规模正确性检查通过，含固定标签23步、轨迹4步、空簇、非默认stream和回退；原版统计量/中心逐位一致，见FUSED_CORRECTNESS.json。生产默认路径未改；候选百万耗时消融已提请确认，尚未运行，不报告加速结论。
- 本轮依赖既有未提交cached/optimized等代码，SOURCE_LOCK记录实际版本；这些既有工作保持原状，不隐式纳入本任务提交。大型trace与数据留在.cache。

### 2026-12-01 T2I中心更新CUDA融合：百万消融完成

- 用户确认继续按profiling结果落地两项融合及组合。协议`baseline/center_update_profile/ABLATION_PROTOCOL.md`，入口`ablation.py`；GPU5、T2I归一化FP32 1M×200/K2000，同初始中心/T=.1/100轮上限/tol1e-5、cached分配、refresh20或迁移>N/8、solve_batch64。独立进程串行4配置各3次fresh分区，中间反序；完整分区边界同上轮，无量化/查询。结果`V100/index_build_optimization/20261201_center_update_fusion/`。
- 原版/仅统计写回/仅方程准备及中心写回/组合的三次均值为11.963798/11.686554/11.218279/11.123532秒，样本标准差.340884/.278274/.029895/.128342秒；相对本轮原版耗时下降2.32%/6.23%/7.02%，组合约1.076×、节省.840秒。组合与单独方程融合差仅.095秒，不据三次观察保证所有场景组合更快。未重测普通/球面KMeans，不跨时段拼接加速比。
- 12次正式分区和4条独立诊断最终中心/标签/倒排顺序/簇计数/逐轮中心位移hash全部一致，最终中心/标签也与上轮profiling一致；均100轮/零回退。输入、源码与同卡无外来进程检查通过FINAL_AUDIT.json。活跃峰值均8.967GiB，内存池预留峰值均9.260GiB；没有观察到全流程峰值下降。
- 独立第50轮中心更新kernel时间原版20.339ms→组合15.543ms，启动数2004→1615；第21轮53.100→47.600ms，第100轮7.445→5.847ms。kernel时间只累加CUPTI真实kernel，不混入annotation/主机等待；它们不作为正式总分区时间分解。
- CUDA实现仍为`baseline/center_update_profile/fused.cu`/`fused.py`，融合统计写回、按active簇构造A/rhs、解后eta缩放与scatter，库bmm/Cholesky/solve及回退保持不变。隔离入口显式启用，未切换生产默认。仅T2I百万已验证，SIFT/LAION和新的查询回归未开展；一致分区输出支持下游输入保持相同，不宣称查询QPS提高。
- 报告/解释见REPORT.md、INTERPRETATION.md，图为PARTITION_TIME.png和UPDATE_DIAGNOSTICS.png，三次原始数据及GPU监测均保留。大型trace和实际工作树源码快照存.cache/center_update_profile/20261201_fusion；既有未提交核心文件未隐式纳入本任务提交。下一优先级考虑求解批次/工作区，其后完整刷新gather加权融合，扩展网格待另确认。

### 2026-12-01 T2I中心求解批次与工作区消融完成

- 用户明确确认统计分组64不变，前轮两融合基础上求解64/256/全部活跃，各关闭/开启工作区复用，另原版共7配置各3次；T2I1M×200/K2000、同初始中心/T=.1/100轮/tol1e-5、cached/增量刷新规则及完整分区边界不变，无量化或查询。协议`baseline/center_update_profile/SOLVE_PROTOCOL.md`；结果`V100/index_build_optimization/20261201_center_solve_workspace/`。
- 原版/融合64/融合256/融合全部/复用64/复用256/复用全部，三次均值秒11.727868/11.166615/10.483819/11.103633/11.218388/10.728011/11.188325。胜出为256且不显式复用：相对本轮融合64再降6.11%（节省.683秒），相对原版降10.61%（1.119×），活跃/预留峰值仍8.967/9.260GiB。全部与全部复用活跃峰值9.448/9.569GiB；显式复用本轮无平均收益，不接纳。
- 独立第50轮融合64→256：kernel15.905→10.834ms，启动1615→910；1327簇由21组求解降至6组。第21轮47.500→40.275ms，第100轮5.873→4.547ms。全部合并代表轮kernel略低而正式总时间较高，具体回退份额尚未拆明，不能仅凭代表轮决定采用。
- 新`solve_workspace.py/.cu`将统计批次与求解批次解耦，支持out缓冲区及各批独立info；库内部空间仍库管理。初次D128直接合并64+1为65产生7.15e-7差异，失败日志保留attempts/direct_batch；最终只合并完整64簇批次，原<64尾批单独处理，“全部”最多两次求解（2000→1984+16）。18组小检查通过；21正式＋7诊断的中心/标签/倒排/计数/逐轮位移全部逐位一致，100轮零回退。输入/源码/同卡监测审计通过。
- REPORT.md与INTERPRETATION.md详述结果、证据和边界；PARTITION_TIME.png/UPDATE_DIAGNOSTICS.png仅PNG。实际工作树源码快照和大型trace在.cache/center_update_profile/20261201_solve_workspace。既有核心未提交工作仍保留。本轮仅隔离入口启用，生产默认未切换；SIFT/LAION未验证此求解配置，无新QPS结论。下一候选为完整刷新gather/加权/一阶统计融合，或跨维度回归，性能网格另确认。

### 2026-12-01 T2I完整分区再profiling与同卡KMeans对照

- 用户明确确认普通/球面/当前融合＋求解256各3次fresh完整分区、独立100轮event/host诊断及1/2/5/21/50/100轮CUPTI。T2I1M×200/K2000、相同实际初始中心/100轮/tol1e-5及现有各向异性T=.1/cached/增量刷新不变，无量化/查询。结果`V100/index_build_optimization/20261201_partition_reprofile/`，入口`baseline/partition_profile/`。
- GPU5串行完成15项：普通8.473124±.058029秒、球面8.509739±.024027秒、当前各向异性10.489246±.033354秒，均100轮。当前版需再节省2.016秒/19.22%才能低于本轮普通。活跃峰值.863/.862/8.967GiB；当前版所有正式/诊断hash与b256_0一致，普通/球面原子累加跨次标签差异约1.5–2.1%原样记录。受控实现不代表最佳库实现。
- 新瓶颈优先级：第50轮分配mm44.557ms、损失写入29.067ms、全缓存argmin9.717ms，约占该轮实际kernel88.5%；第100轮分配约91.0%。第50轮Cholesky＋solve仅6.237ms。故下一步优先缓存更新＋argmin融合，其次统计gather/加权准备，再考虑专用求解器。完整N×K缓存7.451GiB不随变化中心减少；本轮无硬件带宽计数器，不能直接断定损失写入被DRAM带宽限制。
- 独立事件诊断的当前分配/更新跨度8.409/5.909秒，受密集插桩和提交间隙影响，总跨度高于正式10.489秒；不能用其作为正式时间可加拆分。CUPTI只计真实kernel并按最内层scope归因，零missing correlation，正式计时完全分开。REPORT/INTERPRETATION/FINAL_AUDIT、两PNG及原始JSON齐全，trace/源码快照在.cache。
- 技术文献调查见`baseline/partition_profile/RESEARCH_PLAN.md`：GPU Yinyang的距离剪枝需针对各向异性另推界；批量Cholesky内部阻塞/融合可借鉴，但D200和V100需兼容审计，cuSolverDx0.4起移除SM70。未改变算法或生产默认。

### 2026-12-01 融合损失缓存更新与argmin：完成，未接纳

- 用户确认T2I1M×200/K2000、当前融合更新＋求解256与新缓存分配融合两配置各3次，固定算法/初始中心/GEMM形状/完整缓存和计时边界；单卡GPU5串行，另1M逐轮正确性与1/21/50/100轮CUPTI。新隔离入口`baseline/cached_assignment_fusion/`，结果`V100/index_build_optimization/20261201_cached_assignment_fusion/`。
- 新kernel每block一条样本，变化中心计算并缓存新损失、不变中心读旧损失，直接归约最小值，保留完整N×K缓存。3维度小检查（含稀疏/不变、NaN/Inf/并列/负零/非默认stream）通过；百万100轮标签/损失/中心/统计相同，正式和trace最终全部SHA与b256_0一致。
- 当前版三次10.536176/10.682975/10.617334秒，均值10.612162±.073536；融合版10.890634/10.952023/11.131953秒，10.991537±.125418，慢3.57%，不接纳。活跃峰值8.967/8.968GiB，完整缓存未减少，生产默认未改。
- 目标kernel（旧store_losses＋min vs新update_min）第1轮35.055→29.375ms，第21轮38.674→37.217ms，第50轮38.695→42.988ms，第100轮29.687→44.367ms。全部分配阶段第100轮46.148→60.656ms。早期稠密变化有益，后期混合新计算/旧缓存路径回退；逆映射/条件分支/访存和同步为候选机制，无硬件计数器因果分解。旧min仅4个主要reduce kernel，分配launch仅507→501，不能声称减少大量启动。
- 下一候选是按变化状态区分执行路径、统计gather/加权准备融合；更深的GEMM/求解变化需数值验收和新网格确认。尚未达到低于普通KMeans目标。REPORT/INTERPRETATION/ASSIGNMENT_FUSION.png、原始JSON/GPU监测/FINAL_AUDIT齐全；大trace与源码快照存.cache。

### 2026-12-02 T2I分配二维写入/warp归约/混合消融完成

- 用户确认四各向异性配置各3次＋普通KMeans同期3次，T2I归一化1M×200/K2000、相同seed100初始中心/T=.1/100轮/tol1e-5、GEMM形状/完整缓存/中心更新融合＋求解256/增量刷新保持不变；单卡GPU5串行。正式包含全部准备、迭代、最终分配、倒排整理及同步，排除IO/归一化/H2D/JIT，无量化查询。新入口`baseline/assignment_layout_v2/`，结果`V100/index_build_optimization/20261202_assignment_layout_v2/`。
- 完成22项：3个候选分别1M×100轮正确性，15次正式，4条独立CUPTI。当前/二维写入/warp融合/混合/普通的三次均值秒为10.907913/10.374321/10.423613/10.477600/8.477285；标准差.082017/.017455/.120899/.049674/.017081。二维本轮最快，相对当前降4.89%（节省.534秒），仍比普通慢1.897秒，目标未达到。二维与warp仅差.049秒，不宣称稳定跨场景排名。
- 新store_2d以grid.y直接定位样本、grid.x切中心，取消扁平元素行列除法；warp_update_min每warp一条样本、128线程block4条，用shuffle替换block同步。hybrid仅所有中心变化时融合。损失FP32表达式/GEMM不变；逐轮标签/损失/中心/统计一致，正式和trace最终SHA与b256_0一致。原生产默认保持，仅隔离入口可选。
- 目标kernel原store+min/二维store+min/warp在第1轮35.440/34.858/25.486ms，第50轮38.694/38.827/38.768ms，第100轮29.694/29.702/32.577ms。warp前期有效、后期仍回退；二维目标kernel改进很小，不能把全部formal收益归因于取消整数除法。第50轮二维GEMM43.928ms、loss29.168ms、min9.659ms，分配仍主要瓶颈，无DRAM硬件计数器因果结论。
- 活跃峰值四各向异性均约8.967GiB（包含7.451GiB完整损失缓存），普通约.863GiB，未减少缓存。无新QPS结论。Flash-KMeans（2026/H200）和本地cuVS fused_distance_nn epilogue提示下一步优先GEMM+各向异性损失尾部融合，需SM70/FP32数值审计；随后稀疏变化最优值维护。详见README/INTERPRETATION，后续新网格另确认。
- REPORT、INTERPRETATION、SUMMARY、KERNEL_COMPONENTS、FINAL_AUDIT、ASSIGNMENT_LAYOUT.png及原始JSON/GPU监测已归档；大trace/中心标签/源码快照在.cache/center_update_profile/20261202_assignment_layout_v2，不上传。既有未提交核心修改保留。

### 2026-12-02 FP32内积＋损失写入融合：固定输入消融完成，数值门槛未通过

- 用户确认T2I归一化1M×200/K2000、同seed100参考轨迹1/21/50/100轮固定输入，比较cuBLAS＋二维损失写入、自定义FP32内积＋二维写入、同内积融合损失写入；4096样本块，自定义64×64/depth8/256线程，完整argmin。GPU5后台串行，每路径快照预热2次＋正反序各5次，含动态分配/变化中心准备/同步，排除输入恢复/IO/H2D/JIT；无RaBitQ或查询。实现`baseline/assignment_gemm_fusion/`，结果`V100/index_build_optimization/20261202_assignment_gemm_fusion/`。
- 120次正式算子计时完成。三路径中位数ms在1/21/50/100轮分别为cuBLAS98.512/102.831/85.321/46.430，独立自定义127.540/132.896/105.239/52.186，融合107.951/106.947/79.565/42.589。融合相对同自定义独立版均有效（1.18/1.24/1.32/1.23×）；相对cuBLAS前两轮慢9.58%/4.00%，后两轮快6.75%/8.27%。自定义内积前期计算开销抵消融合收益，尚不能推导完整分区加速。
- 前三快照全部逐位一致。第100轮自定义分开/融合相同，标签与cuBLAS全部相同，但完整损失有92075元素差异、max1.3411e-6，最小损失有114元素差异。独立不计时定位显示，前244个4096行块内积全部一致，差异集中在最后576行×432变化中心；该尾块cuBLAS切到volta_sgemm_64x32_sliced1x4_tn，内积208360元素不同。尾块FP64 RMSE cuBLAS1.4724e-8/custom4.0402e-8，不能宣称FP32就逐位一致。
- 按已确认门槛，条件式完整分区入口在启动前停止：正式完整分区试次0，无新QPS。运行中曾误报四快照全部逐位一致，随后已更正并保存最终审计。原参考100轮轨迹SHA与b256_0一致。后续优先候选为尾块保留cuBLAS、按变化中心数选择cuBLAS/融合，未实施或启动新性能网格，不改变验收标准。
- 融合减少内积中间矩阵，本次新增活跃峰值第1轮66.48→29.92MiB；完整损失缓存仍7.451GiB。诊断额外持有两份8GB缓存，须与生产内存区分。独立CUPTI与正式计时分开，无硬件带宽因果结论。REPORT/INTERPRETATION/SUMMARY/ASSIGNMENT_GEMM_FUSION.png、NUMERIC_LOCALIZATION、120试次与FINAL_AUDIT齐全；大型trace/源码快照留.cache。生产默认及其他未提交工作保持不变。

### 2026-12-02 T2I完整分区：FP32融合、尾块回退及形状切换完成

- 用户允许约1e-6损失差异进入完整轨迹，明确确认4种各向异性路径＋普通KMeans各3次，另3条独立轨迹审计。T2I归一化1M×200/K2000、相同实际seed100初始中心/T=.1/100轮/tol1e-5、cached及增量刷新、融合更新＋solve256保持不变。GPU5串行18任务完成，时间包括全部分区准备/迭代/最终分配/倒排整理/同步，排除IO/归一化/H2D/JIT，无量化或查询QPS。
- 实现`baseline/assignment_gemm_dispatch/`；结果`V100/index_build_optimization/20261202_assignment_gemm_dispatch/`。全融合沿用上一轮FP32 SIMT kernel；tail仅完整4096行块融合、尾576行cuBLAS；hybrid变化中心≤1536用tail，否则cuBLAS。100轮实际47轮cuBLAS/53轮融合。未改生产默认。
- 三次均值±样本标准差秒：cuBLAS10.485856±0.134670，全融合10.770181±0.330234，tail10.639652±0.074796，hybrid10.290955±0.111548，普通8.588253±0.174696（精确原始统计以SUMMARY为准）。hybrid平均降1.86%、中位耗时降.68%，仍比普通慢1.703秒；需再降自身16.55%达到同期普通。属于小幅收益，不能保证跨时段稳定比例；全融合/tail分别慢2.71%/1.47%。
- 全融合第64轮起部分最小损失差异，最大1.6391e-6；100轮标签/中心/统计量均一致，最终FP64目标601004.7137309822相同。tail/hybrid逐轮最小损失亦逐位一致。12次正式各向异性输出的中心/标签/倒排/计数/位移SHA全部与b256_0一致。按确认条件，跳过相同分区的重复coverage诊断，无新QPS结论。
- 参考/hybrid活跃峰值8.967GiB，预留9.260GiB；全融合/tail活跃8.971/8.969GiB；完整损失缓存7.451GiB仍保留。小规模边界检查、每轮审计、源码冻结、同卡进程检查通过。REPORT/INTERPRETATION/SUMMARY/FINAL_AUDIT和两PNG归档，完整分区与源码快照留.cache，不上传。后续优先考虑损失缓存遍历及变化中心成本，具体网格另确认。

### 2026-12-04 SIFT：E-means＋残差PQ/AVQ＋cluster-centric查询首轮完成

- 用户提出独立新路线并明确首轮只做SIFT。归一化FP32 1M×128/K2000，官方E-means native FP32/seed100/5 epochs，末尾重新分配；独立query前1000/10000、cosine精确GT/k10、各25档历史top_c。官方源为Faiss归档commit `e1b4bdc2509b9c24e5f1bdd2ce8914eeb9422794`，现有源码位于论文worktree的`paper_analysis/related_papers/software/faiss_e_means/`。初始记录误用外层worktree提交，已更正外部来源字段并保存原元数据；44个正式运行源文件与冻结副本SHA全部一致。
- 隔离代码`baseline/emeans_avq/`：`partition.py`调用官方E-means；`codec.py`训练残差码本及提供PyTorch参考；`encode.cu`每block一向量、256线程评估替换码字；`query.py`将码字片上解码为FP16，再复用cluster-centric WMMA/局部top10。原生产分区、RaBitQ、查询文件保持原状。本轮统一q32/128线程/D128/histogram与FP32内积路由，以控制解码对照；不代表已采用SIFT最新最快backend。
- 固定同一粗分区，比较原向量FP16、普通残差PQ、同码本AVQ；另设AVQ预解码FP16控制。每子空间2维/256码字，全局共享FP16码本，base-only100K/20轮L2训练；AVQ使用原向量方向、阈值.2/最多10轮坐标调整，保留官方严格目标下降且平行误差平方不增加规则，无原向量精排。SIFT共64个uint8码字ID/向量，即4-bit/dim，区别于旧RaBitQ的8-bit/dim。
- GPU4独立进程串行完成3次fresh准备和200个查询点。分阶段求和的准备成本均值±样本标准差秒：FP16 `0.969476±0.137945`、PQ `7.017339±0.148819`、AVQ `7.639421±0.148178`。共同粗分区＋最终分配`.955663`秒、残差`.003866`秒、码本训练`5.812972`秒；PQ编码`.242955`秒、AVQ编码`.865182`秒，布局另计。共同阶段每重复只测一次，按链路相加；不能称各链路独立完整wall-clock三次。构建含必要校验/工作区/同步，排除IO/共同归一化/H2D/JIT/审计保存。
- 最大预算top_c1024时候选覆盖均为1.0：FP16 Recall为`.99300/.99333`，PQ`.74550/.74650`，AVQ`.87570/.87793`（依次batch1000/10000）；全网格AVQ最高`.87570/.87795`。AVQ相对PQ提高约13个百分点，但该4-bit/dim无精排配置未达到.90/.95/.98。10K固定样本的各向异性目标下降5.08%，平行误差平方下降98.36%，重构MSE稍增；不能用训练损失替代查询质量结论。
- 相同top_c40，FP16 QPS为741536/1467265，AVQ片上解码272503/643523。全25档，预解码AVQ/片上解码QPS比值中位数2.666×/2.410×；50档ID和分数全部逐位一致，支持当前解码路径有明显额外成本，尚未用硬件profiling归因至某个具体瓶颈。当前索引张量FP16 249.43MiB、PQ/AVQ66.38MiB（减少73.39%）；预解码恢复完整FP16存储。构建活跃峰值1.225/2.886GiB包含输入及编码入口FP64范数校验工作区，不能混称索引大小或解码临时空间。
- CPU标量/张量编码参考、小规模CUDA查询、实际百万码本抽样128向量编码一致性均通过；另取百万索引3条真实query/top_c40的全部候选做独立打分，三表示top10集合均一致，最大分数误差1.73e-6。3次相同seed的E-means分区hash不同，查询只使用repeat0共同分区/码本；另外两次只用于构建成本重复，没有多种子质量结论。GPU监测638条，无并发外来进程。
- 结果与完整解释：`V100/emeans_avq/20261204_sift_v1/REPORT.md`、`INTERPRETATION.md`、`SUMMARY.json`、`ALL_POINTS.csv`；主图`QPS_RECALL.png`保留低于.85的完整实测曲线，另有`.85–1.0`局部图、解码代价、候选覆盖及构建/存储PNG。`SOURCE_LOCK.json`/`EMEANS_PROVENANCE.json`/`POSTRUN_MAINTENANCE.json`记录正式源码及后续仅JIT缓存/来源元数据维护。缓存、源码快照在`.cache/emeans_avq/20261204_sift_v1/`，不上传。
- 本轮结论：新链路跑通，AVQ编码比普通PQ改善排序质量，压缩存储有效；当前片上解码版本无查询加速且高召回不足，保留原生产链路。后续可评估共同精排或更高码率补质量，以及解码profiling/查表评分，但需另确认新网格；T2I/LAION未运行。旧ScaNN+FP16/RaBitQ只作背景参考，分区/backend不同，不将跨轮差距归因于AVQ。

### 2026-12-04：STPQ Phase 0 离线可行性验证启动（尚未完成）

- 用户要求仅 Phase 0，复用现有 IVF 缓存，在 SIFT/T2I/LAION 1M 上验证残差 PCA、Head FP16、Tail 4/2-bit 的在线剪枝与质量；不修改三个根目录生产文件，不进入 Phase 1/2。用户提供规格实际位于 `baseline/stpq/stpq_codex_design_spec.md`，请求中的 DESIGN_SPEC.md 未存在。
- 隔离入口 `baseline/stpq/offline_feasibility.py`，协议见同目录 README。采用规格 D1=16/32/48/64/96、alpha=1/.8/.65/.5/.4、top_c32/48/64、batch1000/10000、tau .85/.95、query-sort none/pc1，100K base-only PCA/seed100。每 query/簇独立维护 Top-10，每16候选先判断后更新；未使用跨簇或GT门槛。额外保留不剪枝量化质量以区分误差来源。
- SIFT/T2I 使用指定 kmeans_cache；LAION 使用已有 CPU ScaNN AVQ 的原坐标FP32中心/标签缓存 `.cache/partition_ablation/20261201_cpu_laion_v1/LAION/avq/partition.npz`，并非 GPU P0。每数据集内部所有表示固定同一分区；base/query 与 cosine GT SHA 全匹配。
- CPU/GPU 小规模 causal scalar oracle、无剪枝 top10、局部独立门槛、短候选行、partial group/tile、固定阈值等号共检查通过。后台队列 `baseline/stpq/run_phase0.py` 已在 GPU4 启动，SIFT→T2I→LAION 串行；日志/CSV/状态在 `V100/stpq/phase0_feasibility/`。完整网格运行中，最终状态以 QUEUE.json/SUMMARY.json 为准，尚无正式 Go/No-Go 结论。
- 模型 FLOPs/HBM 缩减不是实测QPS。FP16 norm/head 存在舍入，记录 native UB 违反次数，不把 alpha1 宣称浮点严格安全。LAION 是跨模态查询，高固定阈值可能无正例，召回分母为零时留空。门控只使用 local_topk 质量/幸存率/FLOPs，阈值剪枝不能替代它。
- 用户随后授权其他空闲卡并行：确认 GPU5/6 空闲后，仅终止原串行队列父进程1777938，保留 SIFT worker1778011/GPU4；新 supervisor1793892 接管并启动 T2I1793964/GPU5、LAION1793965/GPU6。`run_phase0_parallel.py` 和 `--no-report` 仅改变调度/共享报告写入，网格、质量与理论模型不变；不将并发运行时间用于性能比较。CPU五项边界/因果测试和语法检查再次通过。最终状态见 QUEUE.json，当前完整网格仍在运行，尚无总体门控结论。

### 2026-12-04：STPQ Phase 0 三数据集完成

- SIFT/T2I/LAION各1800条、共5400条离线记录全部完成；GPU4/5/6分卡执行，运行时间不作为性能对比。600条local_topk配置/数据集中质量达标数为46/0/0，Go均0，最终NO-GO。SIFT质量达标的理论FLOPs收益约1.28–1.29倍；T2I/LAION batch10000最佳召回下降为8.599/6.496个百分点。仅对本轮网格有效。
- CSV、分组JSON、MANIFEST、REPORT、COMPLETION与FINAL_AUDIT归档于`V100/stpq/phase0_feasibility/`。五项CPU测试通过，5400条记录数量及参数组合唯一性通过，三个根目录生产文件hash保持不变。PCA缓存/原始数据不上传。停止于Phase 0，Phase 1/2等待用户决定。

### 2026-12-04：STPQ 解耦两阶段离线验证启动

- 用户明确授权新网格：SIFT/T2I/LAION各1M、batch10000、top_c32/48/64，残差PCA/原向量PCA，Dhead分别32/48/64、32/48/64/80、64/96/128/160，R32/64/100/128；额外local_k16/32与精确全局Top-R，总792配置。复用Phase0分区，禁止stpq_v1.cu与生产修改。
- 新入口`baseline/stpq/decoupled_feasibility.py`，实际协议`DECOUPLED_PROTOCOL.md`，四项CPU测试及CPU/GPU小规模ID一致性通过。PCA使用同seed100/100K base未中心化二阶矩，原生D128/200/512；尾码为每32维一个FP16 scale、signed[-7,7]四bit槽，末组补齐；head/旋转query为FP16。存储为打包格式模型，非离线PyTorch显存。
- 同Top-R原向量FP16精排对照分离粗排/量化损失；统计实际R/扫描量及尾部/粗排算术量，<0.5%和<5%均作为待验证假设，不保证实际时间。GPU4/5/6分卡后台运行，supervisor2444426，输出`V100/stpq/decoupled_feasibility/`；最终状态以QUEUE/SUMMARY为准，尚无结论。

### 2026-12-04：解耦两阶段离线验证完成，当前网格无达标项

- SIFT216/T2I288/LAION288共792条全部完成，基于同分区/GT的四项CPU测试、小规模CPU/GPU shortlist与最终ID核对、全网格参数唯一性/覆盖上界/R单调性/Recall公式审计通过。数据与代码来源记录齐全，根目录生产hash未变。
- delta<=.003且D/Dhead>=2：三个数据集均无达标配置。无每簇限额、最小delta配置均为残差PCA/R128/top_c32，Dhead为64/80/160；FP16基线Recall .95572/.93671/.82013；Stage1覆盖 .96050/.62789/.72423；同Top-R原FP16精排 .95525/.62783/.72353；分组4bit最终 .94198/.61524/.70858，下降1.374/32.147/11.155个百分点。原向量PCA同最大Dhead最小下降1.596/48.609/15.514个百分点。SIFT主要受当前表示打分损失影响，T2I/LAION主要受短维粗排候选丢失影响。
- 上述残差配置local16/local32最终Recall分别SIFT .93452/.94103、T2I .49829/.56845、LAION .63566/.68608；每簇限额增加损失。平均R/扫描量 .693%/.819%/.945%，并未都小于.5%；额外尾部/Head算术量 .693%/1.228%/2.079%，不等同实际耗时<5%。模型索引压缩比约1.54/1.71/1.96，含分组padding/scales/旋转及共同元数据，不是实测GPU显存。
- LAION top_c64新旧FP16基线差1个GT命中（.001个百分点），独立同候选形状诊断复现：FP32累加maxdiff6.2585e-7，最终仅query7874第10名不同；其余8个数据集/top_c基线相同。本轮delta统一对本轮基线。详见BASELINE_SHAPE_AUDIT。
- 完整CSV/JSON、REPORT、INTERPRETATION、CLOSEST_CONFIGS、FINAL_AUDIT在`V100/stpq/decoupled_feasibility/`；脚本`decoupled_feasibility.py`/`run_decoupled.py`/`analyze_decoupled.py`。本轮完成并暂停，不实现stpq_v1.cu，不启动新增Dhead/R等网格。

### 2026-12-04：Decoupled v2 定向补测完成（294条配置）

- 用户授权SIFT8bit精排、同模态高维ID及Query-Aware OOD对照；随后确认LAION为原image前1M base＋末448独立image query，并授权下载GIST/Deep及为新数据建普通GPU KMeans固定分区（K2000/seed100/base-only100K/20轮/空簇保留/全量最终分配）。无CUDA新增，三个根目录生产文件hash未变。代码`baseline/stpq/decoupled_v2.py`及`prepare_decoupled_id.py`/`run_decoupled_id.py`，协议`DECOUPLED_V2_PROTOCOL.md`。
- GIST/Deep来自ANN-Benchmarks公开HDF5，文件哈希和来源在PREPARE/MANIFEST。GIST1M×960原独立query仅1000条；Deep使用deep-image-96-angular的9.99M train前1M×96，独立test10K，属于额外低维ID对照。数据/分区/GT留`.cache/stpq/decoupled_v2/`，不上传。原生L2/angular GT不用，统一归一化cosine重算；新三组ID各8条FP64 GT抽查均与FP32 Top10集合一致。
- 所有实验top_c32/48/64，固定候选内原向量FP16基线，head/query FP16、FP32乘加/TF32关闭，group32 signed4bit[-7,7]或8bit[-127,127]、FP16 scale；局部保留128后合并全局R，未用local16/32截断。ID扫描floor(D/{2,3,4,6})、R64/128、残差/原向量二阶矩PCA；SIFT固定残差PCA Dhead64/R128。以0.2个百分点为本轮主要门槛，另保留0.3pp字段。
- SIFT 6条完成，top_c32/48/64 FP16基线95.572/97.445/98.276%，4bit94.198/95.858/96.566%，8bit95.935/97.845/98.688%。均通过delta<=.002；4bit精确复现v1。旋转残差FP16表示与原向量FP16基线舍入不同，当前8bit最终高于原FP16基线不能解释为超过精确FP32。
- ID各48条完成：GIST残差Dhead160/R64，D/Dhead6，三个top_c最终82.820/88.610/91.810%，相对基线均下降.100pp，模型索引压缩比1.63。LAION同模态残差Dhead256/R128，维度比2，最终95.357/96.808/97.567%，下降.134/.134/.089pp，模型压缩比1.30；仅448query，不能外推大样本效果。Deep未达标，最佳为原向量Dhead48/R128，最终89.011/90.448/91.155%，下降6.236/6.695/6.954pp。
- OOD各72条完成：固定test前10K，训练query源文件10000:20000行，保存ID/hash；剔除归一化后舍入5位与test相同的行，T2I训练10K，LAION9994（排除6行）。源文件归一化test与既有cached test逐位一致。Query-Aware使用用户公式中心化Cov(Q)/Cov(R)，分母n，无trace归一化；同时保留纯残差中心化Cov(beta1)和v1未中心化二阶矩，不能混淆。T2I Dhead80/R128最佳beta.5，top_c32/48/64 Stage1覆盖由62.789/63.312/63.573%提高到74.683/75.590/76.067%（+11.894/12.278/12.494pp）；LAION Dhead160最佳beta.75，由72.423/75.385/76.974%至73.459/76.545/78.171%（+1.036/1.160/1.197pp）。改善仍不足以达到原FP16基线；beta为本网格测试集诊断最优，不是独立验证集选定后的盲测。
- 结果路径`V100/stpq/decoupled_v2/REPORT.md`、`ALL_POINTS.csv`、`ID_BEST.csv`、`QUERY_AWARE_GAINS.csv`、`FINAL_AUDIT.json`、`TRAIN_TEST_AUDIT.json`；6个job共294条。4bit-v1/4与8bit标量/零值短尾组/协方差/CPU-GPU候选及精排测试通过，294条数量唯一性/覆盖上界/delta/源码hash审计通过。D/Dhead是理论Stage1维度比、存储为打包模型，不是实测加速或峰值；尚未验证部署kernel及真实Stage2开销。仍禁止实现原STPQ stpq_v1.cu。

### 2026-12-04：Decoupled-STPQ CUDA v1正式验证完成

- 用户确认SIFT1M batch1000/10000、GIST1M batch1000、LAION image1M＋448独立image query，GPU4 V100串行；固定v2分区/PCA，Dhead/R=64/128、160/64、256/128，所有链路top_c16/24/32/48/64/96/128，LOCAL_K16/32/R质量对照。正反序各预热2次＋3×3同步wall-clock，GPU FP32 query到GPU Top10，计入全部动态准备/扫描/归并/精排，排除IO/传输/GT/JIT/静态准备。280条原始记录、140聚合点；没有修改根目录三个生产文件。
- 实现在`baseline/stpq/build_decoupled.py`、`decoupled.py`、`decoupled_stage1.cu`、`tail8_rerank.cu`：FP16残差head，Ktile64的WMMA；一个64线程block处理同簇32query；输出局部16/32/R后GPU全局TopR，4warp/query对group32 int8尾码精排。基线在`baselines_cuda.py`，SIFT沿用v9小/v8大，LAION v6；GIST独立扩展到960维，共享内存90KiB，未经GIST专门调优。融合RaBitQ量化原样提取到`rabitq_quantization.py/.cu`，128/512/960维与原量化器评分/编码/系数逐位核验。
- 目标Recall≥.95（GIST≥.90）最快点：SIFT1000 FP16 tc32/.9504/947598QPS，STPQ local16 tc48/.9665/713244，0.753×；SIFT10000 FP16 tc32/.95574/2037242，STPQ local16 tc32/.95013/1452796，0.713×；GIST1000 FP16 tc64/.9191/40371，STPQ local16 tc64/.9169/290170，7.188×；LAION448 FP16 tc32/.9549107/126908，STPQ local32 tc48/.9589286/186846，1.472×。达标最快点的Recall并非完全相等；GIST倍数包含当前基线实现的限制，不能全部归因于降维。
- 27组CUDA/PyTorch最终Recall及Top10 ID集合全部一致，9组LOCAL_K=R复现v2。局部16/32截断额外损失：SIFT大batch tc32较同预算FP16下降.561pp；LAION local32/tc48较同预算FP16下降1.049pp，仍达本轮.95目标；GIST local16/tc64下降.220pp。不能把local16/32性能和无截断质量混为一谈。
- 常驻FP16/RaBitQ/STPQ分别MiB：SIFT248.94/130.72/191.78，GIST1842.20/932.25/1130.46，LAION984.29/500.32/756.41。含必要索引张量，不含query/临时/池预留。准备成本仅一次观察，包含PCA/量化/布局，不含缓存分区训练；未做完整构建峰值或3次fresh-build声明。
- 阶段event独立采集，tc64/local16尾部精排占比约SIFT12%、GIST7%、LAION6%，未普遍满足<5%假设。local128达到255寄存器且有192字节栈，局部选择/归并是后续优化候选；SIFT暂不接受为性能替代，高维同模态可继续研究，尚无后续性能网格授权。
- GIST发现67条零残差导致原RaBitQ校正inf；隔离适配器将残差贡献置零，重跑GIST正式网格并通过输出审计，旧数据留`attempts/GIST_before_zero_residual_fix`。六配置做反序复测；SIFT三处非目标点仍有波动，全部原始值保留，汇总不挑复测最快值。最终报告/CSV/PNG/FINAL_AUDIT在`V100/stpq/cuda_v1/`，协议`baseline/stpq/CUDA_V1_PROTOCOL.md`。

### 2026-12-04：Decoupled-STPQ CUDA v2 正式验证完成

- 用户确认GPU4单卡串行，SIFT1M batch1000/10000、GIST1M batch1000，以及LAION image前990448条base＋末10000条独立query，两个batch1000/10000。LAION重新以base-only100K/K2000/seed100/20轮普通GPU KMeans建立共同分区、PCA和cosine精确GT；8条FP64 GT检查通过。SIFT/GIST沿用v1固定分区/PCA。均top_c16/24/32/48/64/96/128；SIFT新增local12/16及R64/96/128，GIST/LAION local16/32/R。计时GPU FP32 query到GPU Top10，预热2次＋3×3、正反序；包括动态准备/扫描/归并/精排，排除IO/传输/GT/JIT/静态准备。
- 隔离代码在`baseline/stpq/`：`fused_merge_rerank.cu`每block一query，共享内存堆归并已有序local列表，4warp精排尾码，正常路径不写全局TopR；`decoupled_stage1_v2.cu`仅给v1添加local12；`full_fp16_tiled.cu`为GIST全维FP16做query/candidate双侧Ktile64，将共享内存约90KiB降为6KiB；`cuda_v2.py`为新入口，根目录生产文件hash未变。v1提交f5b3a42和结果保留。
- 952条正式原始记录、476聚合点完成，另84条波动/回退/目标点反序复核。45组小规模、36组全真实query同候选PyTorch尾码/最终ID/Recall检查通过；LAION新分区另128条分散query的完整PyTorch head与精排9组候选/最终ID一致；GIST新旧FP16三预算ID/分数完全一致。所有目标点复核QPS偏差≤0.46%，主表保留原值，不挑复核最快值。
- 达标最快点（SIFT/LAION Recall≥.95，GIST≥.90）FP16 / v1 / v2 QPS：SIFT1000 942613 / 711421 / 904896，SIFT10000 2039902 / 1455570 / 1672824；GIST1000 调优FP16 63953 / 290299 / 305728；LAION1000 183052 / 253103 / 265677，LAION10000 306228 / 440192 / 475270。v2相对FP16为.960/.820/4.781/1.451/1.552×，实际Recall见TARGET_POINTS，不等同精确等Recall。GIST原未调优FP16为40402QPS，不能再沿用v1约7×作为公平优化后比值。
- 相同local/R/top_c融合相对独立归并精排的完整查询加速比中位数为SIFT1K/10K 1.046/1.102×，GIST1K 1.062×，LAION1K/10K 1.039/1.075×；部分小预算SIFT仍小幅回退。SIFT v2-v1总提升还包括减小local/R，不能全部归因于融合。
- ptxas local12/16/32为80/93/124寄存器、零spill；local64为254/零spill，local128为255寄存器/192B栈/416B spill stores/336B loads。因此没有实现无依据的local32共享内存缓冲替代。融合40寄存器/4KiB shared/零spill。GIST公平FP16为80寄存器/6KiB shared/零spill。
- 常驻FP16/RaBitQ/STPQ MiB：SIFT248.94/130.72/191.78，GIST1842.20/932.25/1130.46，LAION974.93/495.59/749.23。静态准备与加载单列为一次观察，未声称3次构建或峰值；v1/v2同索引。SIFT停止128D微调；`AdaptiveSearch`实现D<256回退FP16，D≥256需独立校准能量阈值，无阈值默认FP16，只持有选中索引引用。独立谱阈值校准尚未开展，不从本轮测试拟合，也不承诺能量门槛保证质量。
- 完整产物`V100/stpq/cuda_v2/REPORT.md`、`QPS_RECALL.png`、`STAGE_BREAKDOWN.png`、全部CSV/JSON、`FINAL_AUDIT.json`与`SOURCE_LOCK.json`；调用说明`baseline/stpq/CUDA_V2_README.md`。数据/索引留.cache不上传。启动前曾因局部变量名os冲突退出，修复后重新运行全部网格，失败日志留attempts，未混入主结果。

### 2026-12-05：GPU-ScaNN 分区优化 A2/A5 完成

- 用户确认先完成固定分配求解器消融与高维扩展测试；全部新增实现留 `baseline/partition_opt/`，三个根目录生产文件及本轮依赖的既有kernel哈希未变。用户规格 `gpu_scann_partition_opt_spec.md`，执行协议 `PROTOCOL.md`。单GPU6 V100、独立进程串行，36组×3次正式更新=108次，预热1次，无OOM。
- `solvers.py` 提供与实际旧更新方程一致的分块matrix-free CG r1/2/3/5与rank1；真实调用分组Builder和IncrementalBuilder首轮完整刷新作两种Cholesky对照。计入权重、分组/统计、工作区、求解与同步，排除IO/H2D/JIT/审计；不含分配、量化和查询。A2固定SIFT1M/GIST1M与LAION990448 image base的已有标签/中心。LAION严格10K image查询拆分沿用STPQ v2；本轮求解不使用query。
- A2分组Cholesky→CG3更新时间（ms）：SIFT45.409→39.359（1.15×）、LAION213.808→138.641（1.54×）、GIST749.785→261.261（2.87×）。中心相对误差7.49e-7/1.29e-4/2.02e-4；原目标相对增加约2.76e-12/3.28e-9/1.50e-8。SIFT CG1为22.539ms/2.01×，但缓存已近各向异性收敛解，不能推广到训练前期。LAION/GIST普通KMeans中心热启动，CG1误差约6.23%/6.21%，CG3更适合作为下一轮主候选，CG5精度对照。
- A2新增活跃峰值MiB（分组/全簇缓存/CG3）：SIFT210.92/354.83/33.43，LAION698.06/2597.77/99.63，GIST1643.19/8215.10/176.75。CG3相对全簇缓存节省2.44/7.85GiB，满足规格高维绝对节省门槛；相对分组版只节省0.58/1.43GiB，必须分列。活跃峰值由PyTorch计量，预热后计时基线含输入及库持久工作区，另保存reserved池指标。
- A5为seed100归一化聚簇合成数据N200K/K2000，每簇100行；D128/256/512/960/1536，CG3为9.897/16.535/30.925/57.010/89.843ms，较分组Cholesky快3.38/3.27/4.19/8.83/17.32×；新增峰值24.28/46.14/89.86/166.36/265.01MiB。高维趋势支持省去显式二阶矩阵的收益，不代表真实数据端到端加速已达到目标。
- GIST有10条零向量：首次队列在质量审计时停止，归档于attempts/before_zero_vector_fix；修正为原更新器零范数权重规则后重跑全网格。方向损失仅对非零行定义，实际正则更新目标包含全体行。正式质量审计用每配置第3次更新输出，三次耗时/显存全部保存。
- CPU/GPU显式FP64算子、收敛CG、rank1、有限步目标下降、空簇/零rhs/零向量测试通过；小规模trainer四路径最终标签与统一FP16扫描输出通过。输入三类SHA同case一致，正式源码锁定。结果 `V100/partition_opt/REPORT.md`、`INTERPRETATION.md`、`SOLVER_SUMMARY.csv`、`ALL_TRIALS.csv`、`A2_SOLVERS.png`、`A5_SCALING.png`、`COMPLETION.json`；参考中心仅留`.cache/partition_opt/`不上传。
- A1/A3/A4尚未正式运行：`trainer.py`/`bench_partition.py`已准备基础入口，仍需补原生E-means/cuVS、明确GIST零向量的训练/最终分配规则并确认具体网格。完整分区Recall≤0.15pp、SIFT<3s、LAION≥3×/GIST≥5×均未验收。旧9.554/24.180秒含量化等完整索引成本，下一轮使用同期纯分区计时基线。

### 2026-12-05：A1/A3/A4 端到端分区消融完成

- 用户明确确认12组CG3交叉网格（warm/refine20/0、15/3、15/5、20/5 × frac.25/.5/1），加5个同期基线和匹配CG5，共54组、162次正式fresh分区；每组另有完整预热1次。GPU6 V100串行，SIFT1M/LAION990448 image base＋独立10K image query/GIST1M＋独立1K query，K2000、seed100、T=.1。GIST10个零向量保留，初始中心排除零方向，分配和更新按E2E_PROTOCOL规则。根目录生产文件及冻结依赖哈希未变。
- 隔离实现 `baseline/partition_opt/trainer.py`、`bench_partition.py`、`native.py`、`cuvs_worker.py`、`run_e2e.py`；环境TCR，cuVS原生工作进程用cuvs_env。新路径支持子采样、球面热启动、matrix-free CG3/5精修、早停、最终全量各向异性分配与倒排整理。训练/最终分配/整理均计入分区时间，排除IO/共同归一化/H2D/JIT/量化/查询；FP16布局另列。受控Full/普通/球面全部实际100轮，原生E-means5epochs、cuVS hierarchical100轮且原生初始化。
- 同期Full/普通/球面纯分区均值秒：SIFT10.708/6.215/5.833；LAION26.607/19.676/19.451；GIST75.347/34.036/33.784。Full使用完整损失与增量统计缓存、分组Cholesky。不能与历史含量化的9.554/24.180秒直接计算加速比。
- 按预定规则“相对Full所有预算Recall下降≤.15pp后选最快”：SIFT和LAION都选frac.25/warm20/refine0，分别.469±.149秒和1.191±.024秒，相对Full22.84/22.34×，最大下降.070pp/提升至少.308pp；二者没有实际CG步骤，匹配CG5退化为同算法重复，不能归因于CG。SIFT CV .322→.393/max1982→2415，LAION CV .411→.467，均衡门槛未全部通过。
- GIST按上述规则选frac.25/warm15/refine3 CG3，2.092±.079秒、36.02×，相对Full所有预算至少提升.940pp；但比普通/cuVS最差低10.440pp且均衡变差，不通过综合验收。同参数CG5为2.354秒，相对Full至少提升1.000pp，没有解决与普通/球面的质量差距。
- 补充逐项综合验收（保留原选择规则与原始数据）：SIFT暂无同时满足质量/均衡/速度的配置。LAION全量warm15/refine3 CG3为4.037±.006秒、6.59×、最大下降.056pp，CV .411→.378/max1572→1520，且目标.95扫描量降低，满足本轮综合要求。GIST frac.5/warm20/refine0为3.733±.100秒、20.18×、相对Full至少提升6.180pp，CV .540→.485/max1719→1660；.90扫描量53528→31479，.95在top96达到.9665（扫描63233），Full在本网格未到.95。GIST通过的是无CG精修配置，不能表述为CG端到端算法胜出。
- 全过程活跃峰值Full/上述综合代表配置GiB：SIFT8.424/.699（仍有均衡退化），LAION11.851/2.068，GIST19.102/5.481。整条流程同时取消N×K损失缓存、K×D×D统计缓存并改变训练样本/轮数，峰值下降不能单独归因于CG；A2单步CG归因保留原结论。cuVS用统一CuPy/RMM活跃分配器，池预留/上下文排除。
- 统一FP32内积选簇、全维FP16扫描（无量化）、cosine GT，top_c32/48/64/96；SIFT/LAION两个batch，GIST1K，共360质量点。候选覆盖率与FP16最终Recall分列；目标扫描量取实际达标点，无插值。LAION/GIST球面基线在全部预算下高于Full，说明降低各向异性目标/固定分配求解误差不能保证候选路由质量提高。参数选择使用本轮query，仅作探索性消融；没有新增QPS、其他seed或独立验证集盲测。
- 小规模六受控配置/native接口检查、54份最终分区2048样本FP64分配核验、中心/标签尺寸与计数、输入GT哈希、选择规则、冻结源码审计通过。实际输出指纹在OUTPUT_PARTITION_HASHES.json；RESULT.manifest继承的旧partition指纹只描述数据加载源，不能当新分区指纹。GPU_MONITOR从LAION期间起覆盖87次采样，GPU6最大并发进程1；未覆盖初始SIFT全过程。
- 正式输出 `V100/partition_opt/e2e/REPORT.md`、`INTERPRETATION.md`、`FINAL_AUDIT.json`、`FINAL_REPRESENTATIVES.csv`、`CONFIGURATION_GATES.csv`、`PARTITION_SUMMARY.csv`、`ALL_POINTS.csv`、`TARGET_SCAN.csv`及4张PNG。54份原始RESULT保存三次耗时/轨迹/峰值；实际分区缓存 `.cache/partition_opt/e2e/`不上传。A1/A3/A4执行已完成，实验完成不等于三数据集全部科学验收通过。

### 2026-12-06：W1 分区阈值决胜实验完成

- 用户批准48配置固定轮数：SIFT1M/LAION990448 image base＋严格独立10K image query/GIST1M＋1K query，各frac=.5/1；球面20轮两配置与球面15轮＋CG3精修3轮×7个T（.02/.05/.1/.2/.4/.6/.8）共16配置/数据集。GPU6 V100独立进程串行，seed100、K2000，预热1次＋正式3次，共144次构建、960个质量点。全部三次输出均审计；原生产与依赖源码哈希未变。
- 新代码仅在`baseline/partition_opt/`：`t_sweep.py`、`test_t_sweep.py`、`report_t_sweep.py`、`interpret_t_sweep.py`，协议`T_SWEEP_PROTOCOL.md`。保持已存trainer与FP16扫描器；计时含抽样/准备/训练/最终分配/倒排整理/同步，排除IO/归一化/H2D/JIT/量化/查询审计，不测QPS。球面最终按IP分配，CG按对应T各向异性分配；旧e2e warm20/refine0仍有各向异性最终分配，两者不能混称。
- 决策：本轮没有CG配置在三个数据集同预算下全面稳定胜出；建议W2默认球面KMeans，CG保留为各向异性目标的可选加速求解器。frac1球面 vs 质量代表CG分区均值秒：SIFT1.231 vs1.240(T=.1)，LAION4.005 vs4.129(T=.05)，GIST7.014 vs7.113(T=.05)。同预算top64 Recall三次均值分别98.404% vs98.214%、98.497% vs97.956%、93.773% vs93.427%（前两者10Kquery，GIST1K）。GIST T=.1仅83.670%，调T有效改善但仍略低于球面。
- 达标扫描成本有小幅权衡：LAION10Kquery目标.95，frac1球面17131向量/query，CG T=.1为16222（约少5.3%，实际Recall96.961% vs95.507%，均top32）；GIST目标.90为30947 vs30439、.95为62321 vs61429（CG T=.05，均top48/96）。仅四档32/48/64/96实测达标点，无插值；不代表严格等Recall或完整扫描预算下优势。SIFT CG T=.1达标扫描量更高。
- SIFT均衡尚未严格验收：全量球面1.231±.001s、CV最差.3328、最大簇1960、空簇0，半量球面.660s/CV.3536/最大2223。较原Full CV约.322仍高，16配置无同时通过Recall≤.15pp退化、CV/max/empty不劣且<2s的配置。极低T改善均衡但质量严重下降，不能称修复完成。
- GT Top10 cosine均值/中位数：SIFT .910316/.909413，LAION .799971/.813963，GIST .902301/.904875。实际单位范数η=T²(D−1)/(1−T²)，SIFT T=.02/.05、LAION/GIST T=.02出现η<1，保留原实现且未裁剪。这些小T点不属于增强平行惩罚；GT相似度只作诊断，不能直接当最佳T。子采样路径峰值包含GPU全量输入与训练子集副本，故frac=.5峰值可能高于frac=1。
- CPU/GPU小规模数学及固定轮数测试、每次最终分配2048样本FP64审计、相同输入/初始化、144次轨迹轮数与48份输出检查通过。GPU监测123次采样最大并发1，覆盖SIFT中段至结束，非启动全过程。三次固定seed重复反映计时/原子归约波动；T调参为探索性结果，未做独立seed/验证集确认。
- 完整结果`V100/partition_opt/t_sweep/REPORT.md`及`INTERPRETATION.md`；`SUMMARY.csv`、`BUILD_TRIALS.csv`、`ALL_POINTS.csv`、`QUALITY_SUMMARY.csv`、`TARGET_SCAN.csv`、`CONTRASTS.csv`、`MEAN_CONTRASTS.csv`、`SIFT_GATES.csv`；图`T_EFFECT.png`和`RECALL_SCAN.png`。每配置`RESULT.json`保留三次时间/显存/质量/轨迹与缓存指纹；分区`.cache/partition_opt/t_sweep/`不上传。W1执行完成，W2全链路评测尚未运行。

### 2026-12-06：最终实验范围定型与高维文本阶段1预检

- 用户正式选定GPU球面KMeans `spherical_f1` 为默认分区，附frac=.5建库对照；主测高维ID/同模态，取消W4路由校准和后续跨模态T2I。分区及全链路对照必须加入已有E-means（`baseline/emeans_avq/partition.py`）。根目录生产文件不修改；各阶段先汇报再进入下一阶段。
- 阶段1拟新增Cohere Wikipedia768D及OpenAI-ArXiv1536D。Big-ANN源文件8字节头实测分别35M×768、2,321,096×1536，HTTP Range206可用。Cohere标准查询来自Simple Wikipedia，因此拟从English base语料重新划出独立验证/测试，与训练base严格隔离；具体划分和网格仍待确认。
- 预检/home仅余约5.3GiB、/tmp约3.1GiB，两份FP32百万底库本身约8.58GiB；已请用户释放空间或提供其他目录，没有删除缓存或下载完整数据，没有启动正式评测。
- 待确认协议`baseline/stpq/FINAL_STAGE1_PROTOCOL.md`；结果目标`V100/e2e_final/stage1_new_datasets/`。后续阶段2包含分区基线与全链路GPU常驻查询；现有CUDA v2旧分区结果不代表新球面分区链路已验证。

### 2026-12-06：阶段1磁盘空间问题已解决

- 用户要求检查其他挂载盘并清理不再需要的缓存。没有其他足够空闲的持久盘；清理pip下载缓存、Conda安装压缩包/索引/解压缓存，以及已完成标准化转换的GIST/Deep原始HDF5下载副本，实际释放27.02GiB，/home可用32.26GiB。未删除任何实验结果、GT、分区/索引缓存、标准化数据，也未修改环境目录。
- GIST/Deep标准化base/query哈希与原manifest一致，来源与原始文件hash保留；以后重新预处理或使用Deep全部原始数据需重新下载HDF5。当前STPQ/分区评测直接读取保留的.npy。TCR PyTorch、cuvs_env主要模块导入、cuvs_bench_env Python/NumPy/NVCC检查通过；未运行性能测试。
- 逐项审计`V100/e2e_final/stage1_new_datasets/DISK_CLEANUP.json`及说明`DISK_CLEANUP.md`。新数据拟存`.cache/e2e_final/`，正式阶段1网格仍待确认。

### 2026-12-06：高维文本阶段1已授权并后台提交

- 用户确认“开始完成阶段1的实验，记得后台提交”。沿用`baseline/stpq/FINAL_STAGE1_PROTOCOL.md`：Cohere Wikipedia768D、OpenAI-ArXiv1536D各从公开源前1.03M行随机划分1M base/10K validation/10K test，seed100，归一化FP32，排除跨集精确相同向量；source ID/文件哈希及前缀抽样局限记录。所有训练只用base。
- 新代码仅在`baseline/stpq/`：`prepare_text_stage1.py`下载/划分，`final_stage1.py`离线质量，`run_final_stage1.py`串行队列，`test_final_stage1.py`正确性。球面K2000/全量20轮＋最终全量IP分配，100K base残差未中心化二阶矩PCA；768D head128/192/256/384，1536D head192/256/384/512，R64/128、local16/32、top_c32/48/64/96、8bit/group32/half scales。
- 每数据集验证128行，要求全部4预算/两个query前缀delta≤.003且D/Dhead≥2，按最小head/R/local选择并冻结；独立test只验所选配置8行，不用test反调。无达标配置则NO-GO，不因理论维度比高就声称实际加速。本轮无QPS或三次构建性能结论，准备成本是一次观察，索引字节为必需张量模型。
- GPU2小规模测试通过分配、扫描/归并/精排与dense参考、8bit零组/padding、GT FP64检查、并列ID规则、带人工重复的跨集去重与选择门槛，见结果目录`CORRECTNESS.log/JSON`。最初编译检查因后台PATH缺少TCR/bin未找到ninja；补齐PATH/CUDA_HOME后通过，环境未重新安装。
- 后台下载进程PID2414842、评估队列PID2420564，均独立session。最初shell nohup启动的下载PID2411389未存活，检查发现后改为start_new_session并确认存活。当前下载Cohere，评估等待数据；下载每16MiB提交检查点，质量每head保存检查点。队列自动找空闲≥30000MiB V100，两数据集同卡独立进程串行；状态以`V100/e2e_final/stage1_new_datasets/QUEUE_STATUS.json`和各数据集PROGRESS.json为准，不能把已提交记成已完成。
- 数据/分区/PCA/GT留`.cache/e2e_final/stage1/`不上传；脚本、协议、日志及后续CSV/REPORT在Git维护。恢复和查看命令见`baseline/stpq/FINAL_STAGE1_README.md`。阶段1完成后先汇报，尚未授权启动阶段2具体测量。

### 2026-12-06：阶段1进度检查与网络中断恢复

- 检查发现原下载在Cohere 2,499,805,184/3,164,160,008字节（79.00%）处遇到连接超时和代理隧道RemoteDisconnected，12次重试后退出；原串行队列随之报错退出。尚无完整数据划分、分区或正式质量点，OpenAI尚未开始。GPU有空闲，/home仍约30GiB，故本次阻塞来自网络。
- 同一偏移实测直连与环境代理均已恢复HTTP206，Range/长度正确。隔离下载脚本新增直连/代理回退、暂时网络错误持续退避重试、单实例文件锁；继续保留Range/ETag严格验证，文件系统与源版本错误不掩盖。模拟Range/ETag检查和py_compile通过；未更改实验参数或生产代码。
- 已从原提交断点后台恢复。先用直连成功增加已提交字节至2,516,582,400，但16MiB耗时约90秒；代理1MiB实测1.96秒，因此最终优先使用已恢复的环境代理，失败回退直连。当前下载PID2700234、串行队列PID2700339（替换本次初始恢复2697174/2697318）。原失败日志/状态保存在`V100/e2e_final/stage1_new_datasets/attempts/download_network_failure_01/`，直连恢复记录在`attempts/recovery_direct_slow/`，最新启动记录`RECOVERY_LAUNCH.json`。后续是否进入GPU评估以实时状态为准，不能将重新启动等同完成。

### 2026-12-06：阶段1 Cohere离线验证完成，OpenAI下载中

- Cohere768D已完成1M base/10K验证/10K独立test划分、球面K2000全量20轮、base-only残差PCA及全部128验证点；排除2条跨集精确重复query，base内部85条重复保留。CPU源行与归一化向量无跨集交集；验证/test各8条FP64 GT抽查ID完全一致。
- 验证集冻结Dhead192/R128/local32后，独立test 1K/10K×top_c32/48/64/96共8点均通过delta≤.003，GO。最差验证下降.053个百分点，最差test下降.059个百分点；维度比768/192=4仅为粗扫理论维度比，尚无新CUDA QPS结果。test10K在top_c48时FP16 Recall95.207%、STPQ95.155%，top_c64为96.413%/96.354%，top_c96为97.746%/97.687%；top_c32为93.206%/93.151%，未达绝对.95，不应把相对误差门槛等同全部预算绝对Recall达标。
- 必需索引张量模型STPQ961.799MiB、FP16 1474.533MiB（1.533×压缩比）；离线临时解码张量不计入该模型。球面分区5.905秒为一次观察，不作三次均值结论。
- 数据集结果在`V100/e2e_final/stage1_new_datasets/COHERE/`，包括VALIDATION.csv、TEST.csv、SELECTION.json、RESULT.json、输入与GT审计。已核对128验证＋8冻结测试记录完整无重复及门槛计算。总REPORT.md/ALL_POINTS.csv现包含Cohere；OpenAI-ArXiv1536D仍在后台下载（本次检查约42%），队列等待其数据准备后自动使用GPU1串行评估。阶段2未启动。

### 2026-12-06：阶段2本地三数据集预检与待确认协议

- 用户改为先开展LAION990448同模态/GIST1M/SIFT1M阶段2，保留阶段1下载目录与文件，等文本数据就绪后再追加。本轮先核验版本与具体网格，未启动新性能测量。
- 实测TCR为PyTorch2.6.0+cu124/Python3.10.20；cuvs_env为cuVS/pylibraft/RMM26.2.0、CuPy14.0.1，相关模块需LD_LIBRARY_PATH指向环境lib后可导入。三个Conda环境均无Faiss；按用户范围本轮明确缺席。RaBitQ为cuvs_rabitq本地修改源码/静态库，VERSION26.06.00、HEAD52793fc83b61d52e44922b45d0e7a764ca24c657，不能标为无修改发行版。E-means沿用既有native FP32入口。
- 完整待确认协议`baseline/stpq/FINAL_STAGE2_PROTOCOL.md`：2A六配置/数据集（Faiss缺席），2B固定STPQ维度与local/R、SIFT回退FP16；外部IVF13档nprobe、CAGRA90档候选/迭代/宽度网格。建议E-means低维也回退FP16，原系统使用pre-STPQ已接纳优化查询。原始生产文件及其他未提交改动保持不变。
- 注意GIST10条零向量：原生L2 RaBitQ需独立零ID/零得分处理并计入查询开销，才能与cosine GT口径一致。高维FP16双方K-tiling；新分区下重新测全链路，不沿用旧CUDA v2 QPS作新结果。目标结果目录`V100/e2e_final/stage2_local/`，文本数据尚未自动纳入正式阶段2网格。

### 2026-12-06：阶段2授权、Faiss GPU安装与后台执行

- 用户确认2A/2B具体协议及SIFT D<256 FP16回退；SIFT Ours与同分区Full FP16共享一次结果。追加Faiss GPU球面20轮、frac1/.5，两档max_points_per_centroid≥1000避免隐式512K上限，内部CPU更新及搬运纳入计时。
- 在既有TCR中用`pip install --no-cache-dir --no-deps faiss-gpu-cu12`安装约48MB wheel，distribution1.14.1.post1/module1.14.1，get_num_gpus()全局8/隔离进程1，未创建环境、未升级其他依赖。小规模GPU训练/最终分配通过。Faiss原生分配不被Torch活跃计数器覆盖，总活跃峰值暂标未知，采样进程显存含上下文与池、仅作诊断。
- 新代码只在`baseline/stpq/final_e2e/`，协议`baseline/stpq/FINAL_STAGE2_PROTOCOL.md`更新为已确认；数据注册支持以后追加。结果`V100/e2e_final/stage2_local/`，缓存`.cache/e2e_final/stage2_local/`不上传。根生产代码及既有未提交工作未改，stage1下载与文件保留。
- GPU6独立session队列PID2842598，2A三数据集×8配置×3正式构建，含Faiss两档。每方法独立进程，失败记录后继续其他配置；2B通过setup/QUERY_READY.json正确性门槛后自动接续。状态以QUEUE_STATUS.json为准，提交不等于完成。恢复命令见该代码目录README。
- 本次阶段快照：SIFT/LAION各8组2A完成，GIST待队列完成；SIFT球面f1 1.238±.018s、Faiss f1 4.354±.079s；LAION球面f1 4.013±.003s、Faiss f1 13.175±.396s。仅分区准备成本，最终结合质量/扫描量分析；尚无2B完整QPS结论。
- 自有FP16、STPQ、原8bit扫描在128/512/960维小规模检查通过：FP16 dense top10相同，STPQ尾码精排ID相同、分数误差≤1.2e-7，原8bit与独立密集公式邻居一致。cuVS flat/PQ/CAGRA以及RaBitQ两种量化策略均核验实际维度；具体记录在setup/。
- 接入发现本地cuVS RaBitQ GPU build输出逐向量short-code，LUT16需要逐簇转置；官方load_transposed在加载时完成转换。隔离桥接器补充同等GPU转置、纳入构建时间；未修改第三方源码或搜索算法。原失败样本保留setup/attempts/rabitq_untransposed，修复后小规模全探针Recall≥.975。GIST零向量单列ID和0分合并，开销计入搜索。
- cuVS公共基线使用cuvs_env26.2.0；RaBitQ仍为既有本地修改26.06源码/静态库，编译命令/源码与库hash记录RABITQ_BUILD.json。正式查询均正反序2warm+3×3均值、固定第一份构建索引，保留所有原始点；源码指纹/输入指纹/GPU占用监测随结果保存。当前采样未见GPU6外部进程重叠，最终仍需完整审计。
- 查询实现门槛现已通过并写入`setup/QUERY_READY.json`：8项自有查询数值检查、6项独立阶段重放ID/分数逐位一致、15项三维度原生baseline小规模检查；后台无需人工介入即可由2A转入2B。诊断时间仅用于拆解，不能作正式QPS。

### 2026-12-06：阶段一OpenAI转至空闲GPU7

- OpenAI1536D下载及1M base/10K validation/10K test无交集划分已完成；原队列2700339仍绑定Cohere使用过的GPU1，因其他任务占用而等待。用户要求检查其他空闲卡后，恢复到GPU7，保持原离线网格、缓存、数据及GT流程。
- 为避免阶段二GPU6任务间隙被自动选中，`run_final_stage1.py`新增可选`--gpu`参数；最终命令显式`--gpu 7`，后台队列PID2885211。首次自动重启短暂选到6后立即终止启动进程组，未产生OpenAI正式质量结果；迁移记录`V100/e2e_final/stage1_new_datasets/GPU_RESELECTION.json`。阶段二独立保持GPU6。
- Python编译检查通过，实时状态已确认为OPENAI/evaluating/GPU7；完成与否仍以RESULT.json为准。Cohere已完成GO结果不重复运行。

### 2026-12-07：阶段一完成、阶段二进度核验

- 阶段一Cohere/OpenAI各128验证点＋8独立测试点全部完成、GO。Cohere冻结192/128/local32，最差test下降.059个百分点；OpenAI冻结256/64/local32，最差test下降.053个百分点、验证下降.120个百分点。理论粗扫维度比4×/6×，尚非CUDA吞吐结论。OpenAI test10K top32 FP16 .95641/STPQ .95590。
- 阶段二2A 24配置×3正式构建全部完成。球面f1/Faissf1均值秒：SIFT1.2376/4.3539、LAION4.0130/13.1754、GIST6.9974/22.1837；E-means更快(.5677/1.5378/3.4614s)，但当前离散预算下达到质量门槛需要扫描更多样本。
- 2B已结束，22独立链路完成＋SIFT FP161项别名，4项失败：LAION/GIST的Ours与E-means+STPQ均在小batch正序top_c256触发`candidate limits`；`fused_merge_rerank.cu:57`限制候选簇数≤128，不能把9个已保存单向点当完整正式曲线。需扩展归并容量并验证，或等价多阶段归并后按原网格复测；当前尚未修复/重新后台提交。
- GPU6监测2442条采样未发现外部进程重叠（采样不能证明间隙内绝无干扰）。CAGRA常驻分配差分仅约122MiB，未覆盖查询仍需持有的外部base存储，不能作为完整索引显存结论；后续必须补计原向量/别名审计。阶段二完整QPS与显存优势尚未验收。审计快照`stage2_local/PROGRESS_REVIEW_20261207.json`。

### 2026-12-07：STPQ融合容量修复与CAGRA显存更正

- fused归并tc动态共享16tc字节＋固定R空间2048字节，支持tc≤1024，跨步初始化；tail/scales地址乘法size_t，未融合参考同步加固。Full FP16入口扩至1536D，64D双侧tiling不变。根生产文件未改。
- 48组容量测试全部逐位一致（tc32/64/128/256/512/1024、四种维度、两种local/R、并列/填充/debug）；head192/256及Full768/1536四组扫描对密集参考ID一致。证据stage2_local/setup/MERGE_CAPACITY_CORRECTNESS.json。只验证正确性，尚不声称修复后QPS无回退。
- cuVS26.2公开dataset/graph接口小规模五维度审计确认CAGRA别名输入FP32。DeviceTensorView.strides为DLPack元素单位，不能按CAI字节直接用；新运行清点真实视图跨度并去重。旧百万RMM差分补外部原向量后SIFT610.352/LAION2055.373/GIST3784.180MiB，明确重建口径，原RESULT/耗时/Recall保留。旧图/报告留attempts/pre_capacity_fix_accounting，修正版汇总已生成。
- 步骤2补四条STPQ链路＋步骤3两文本2A/2B的待确认协议：baseline/stpq/FINAL_STAGE2_RECOVERY_TEXT_PROTOCOL.md。原网格含tc2000，新fused上限1024；建议2000走未融合等价回退并全部计时，需确认。文本CG3尚无最优T，拟沿用.05并明确非新数据调优。正式补测尚未启动。

### 2026-12-07：用户确认步骤2/3，后台恢复并扩展文本

- 已确认13档top_c保留至2000；CUDA v2在tc≤1024走fused，2000自动走未融合等价归并+尾码精排，计入全部开销并记录merge_backend。四种高维实际routing回退检查与显式参考ID/分数逐位一致，独立PyTorch尾码误差检查通过；另768D原RaBitQ密集公式核验通过。证据`stage2_local/setup/RECOVERY_CORRECTNESS.json`。
- 新启动器`baseline/stpq/final_e2e/recovery_queue.py`：GPU6单卡串行，先LAION/GIST Ours/E-means四条构建链路，再两文本2A/2B和五数据集汇总。后台PID279520，控制状态`V100/e2e_final/recovery_text_20261207/STATUS.json`。提交后已确认LAION Ours正式正反序查询运行，后续完成情况以RESULT为准。
- stage2_text直接复用阶段1base/test文件及精确GT（symlink/mmap），不改下载目录、不复制9GB大数据；head/R/local分别192/128/32和256/64/32，验证集定参保持冻结。新增结果/缓存按scope隔离。
- OpenAI1536D原系统pre-STPQ full-D RaBitQ扫描入口限制1024D，q32所需共享内存144KiB超过V100单block容量，明确记unsupported_dimension，不擅自替换扫描算法。其他方法继续；外部库新维度先smoke再正式测量，失败记录保留。
- 原失败partial和旧汇总归档`stage2_local/attempts/pre_recovery_20261207/`；五数据集汇总通过SOURCES.json追溯来源。无根目录生产代码改动；此前未提交研究工作保留。
- 恢复更新：四条STPQ链路已全部完成（六条batch曲线/78汇总点/156正反向观测），RECOVERY_COMPLETENESS通过。Ours LAION b1000/b10000在.95门槛为360963/772666 QPS，GIST b1000在.90门槛395381 QPS；同门槛网格最快Full FP16对照为1.351×/1.412×/3.897×，实际Recall见原始点，非完全相同Recall插值。
- 文本smoke发现native_query缺少DIMS导入，已修复并归档接入失败，正式文本尚未开始时重启调度器为PID286355，四条完成结果跳过复用。输入shape/GT/互斥划分核对通过。当前进度见recovery_text_20261207/STATUS.json，阶段报告同目录REPORT.md。
- OpenAI CAGRA smoke最低预算(32,16,1)在8192条随机1536D合成数据上Recall=.8125，原>.85门槛误将近似预算不足当成接入失败；改用已授权网格高预算(1024,auto,4)在空闲GPU7仅做正确性复核，Recall=1.0、ID有效，正式GPU6网格不变。失败marker已归档并解除，native10项接入检查全部通过；证据stage2_text/setup/attempts/cagra_low_budget_gate/RESOLUTION.json。

### 2026-12-07：W3同模态静态跨集合去重授权与后台启动

- 用户确认LAION990448同模态Q100/1000/10000、tau .85/.90；SIFT1M同三Q/tau .95；GIST1M Q100/1000、tau .90/.95。GPU7独占，CPU8–15，与阶段二GPU6/CPU0–7隔离；新代码仅baseline/e2e_dedup，输出V100/e2e_dedup，不改根生产文件或阶段二。完整协议baseline/e2e_dedup/PROTOCOL.md。
- 精确cosine阈值诊断：LAION10K在.80/.85/.90/.95正例占比67.13/47.11/22.38/5.03%；GIST1K为100/99.1/74.4/5.5%；SIFT10K在.95为26.85%。6条边界query已全库FP64复核、标记一致；阈值标签不是人工语义重复GT。证据preflight/THRESHOLD_REPORT.md与BOUNDARY_AUDIT。
- Ours球面f1+STPQv2（LAION256/128/local32、GIST160/64/16，SIFT FP16）及原ScaNN+RaBitQ扫描15档top_c1至2000，Top10后FP64原向量余弦核验。NeMo沿用已审计的固定S官方KMeans＋簇内全pairwise跨集合适配，14档K8000至1，batch1024；SemHash官方USearch M16/efConstruction128，8×8 ef_search/k_init，保留native1000候选扩展并记录实际数量。
- 统一主存FP32 query到主存标记/保留ID（包含精确核验、传输与诊断witness回传），正反序各2warm＋5formal，共10次中位/IQR；每索引准备一次，准备+单次查询总成本与含原向量常驻量单列。所有图仅来自RAW.csv，严格Pareto函数、无平滑、PNG；禁止polished路径。
- Ours/原系统三维度接入与SemHash/NeMo小规模检查通过；Pareto、指标及源路径保护3项单测通过。NeMo临时Parquet/Ray位于本任务专属/dev/shm目录以避免/home不足；已修复Ray Unix socket路径过长问题并复核通过。GIST零向量只在NeMo原生聚类中跳过，正阈值下cosine0不构成重复，原ID映射保留。
- 后台队列PID356590，状态QUEUE_STATUS.json，GPU_MONITOR记录外来占用；若出现外来GPU7进程会停止自身任务并标无效，绝不终止其他任务。首个SIFT Ours已完成45配置/450次正式计时，标记重复一致；其余方法/数据集仍在队列，不代表四方法最终完成。NeMo低K全pairwise可能较慢，逐配置持久化，不缩减规模或悄悄改成ANN。

### 2026-12-07：W3 SemHash跳过完全匹配修正与NeMo缓存核对

- 用户确认恢复历史skip-record-exact口径。W3原SemHash在每次query调用中执行remove_exact_duplicates，遍历1M条base记录；S:i/Q:i记录ID不相同，此步骤增加开销。实例私有函数globals改为透传记录，仅跳过该步骤；保留同一USearch M16/efConstruction128构建、8×8参数网格、原生1000候选扩展、余弦复算及FP64 witness核验，不修改安装包。
- 小规模同图3档预算核对flags/witness/scores/retained及候选请求序列完全一致，共享包globals未改，证据`V100/e2e_dedup/setup/semhash_CORRECTNESS.json`。指标/严格Pareto等3项单测通过。报告入口拒绝将record_exact_matching非false的SemHash数据混入当前主曲线。
- 旧SIFT完整SemHash、LAION部分SemHash及当时图表原样归档`V100/e2e_dedup/attempts/with_record_exact_20261207/`。修正版后台队列PID1646915、SIFT worker1647047已启动，当前仍在建图；新QPS尚未产出，不能提前声称恢复到历史速度。启动记录`setup/SKIP_EXACT_RESTART.json`。已完成自有链路复用，不重复运行；阶段二GPU6进程286355保持运行，W3后续GPU任务仍隔离在GPU7。
- NeMo源码审计确认`CachedNeMoRunner`构造时每K对S聚类一次并保留centers/labels/partitions/router；route/query无fit或pipeline.run，只路由新query并调用官方簇内pairwise。不同Q/tau/计时重复复用同一runner，聚类与准备成本单列；不同K仍各自构建。证据`setup/NEMO_CACHE_AUDIT.json`。保留此前簇内完整pairwise（含S–S）适配，不改为新算法。

### 2026-12-07：CUDA v2 LAION/GIST组会图

- 按用户要求从原始LAION/GIST POINTS.csv重绘，仅保留两数据集三面板、去除v1，v2标STPQ，FP16标No quantization，保留RaBitQ及GIST K-tiled强对照；PNG、绘图点、目标点和来源hash位于`V100/stpq/cuda_v2/meeting_laion_gist/`，入口`draw/draw_stpq_cuda_v2_meeting.py`。原图/测量数据保留，未重新计时。
- 本图是此前普通GPU KMeans固定分区上的表示/查询消融，区别于当前阶段二球面分区主实验；相同Recall门槛下STPQ相对FP16为LAION1.451×/1.552×、GIST相对K-tiled4.781×，实际Recall不完全相等。完整测量及配置选择口径见新目录README。

### 2026-12-07：统一图表样式与三数据集分区显存补测完成

- 用户确认只补显存诊断，既有2A分区耗时直接复用。GPU6独占、CPU16–23，SIFT/LAION990448/GIST，五方法（自有球面f1/.5、Faiss球面f1/.5、cuVS balanced），每项预热1+正式3；15配置/45正式构建全部完成。未改根目录生产代码、未重扫查询，W3保持GPU7。
- 结果`V100/e2e_final/partition_memory_diagnostic/`：PROCESS_PEAK_MEMORY.png为NVML进程采样峰值（含上下文、内存池）；ACTIVE_PEAK_MEMORY.png单列Torch/RMM活跃峰值；Faiss活跃峰值未知，标N/A。TRIALS.csv保留每次构建，原始NVML_SAMPLES.csv与窗口JSON完整保存，VALIDATION.json核对45窗口及峰值通过；未检测到外来GPU进程。请求10ms采样，实际最大间隔143–240ms，采样峰值可能漏短瞬态，不能称精确瞬时峰值。
- 进程采样峰值GiB（全量自有/Faiss全量/cuVS）：SIFT1.418/2.365/.809；LAION4.271/3.836/2.270；GIST7.664/5.527/4.053。构建显存优势不普遍成立；自有在SIFT低于Faiss，在高维两集高于Faiss，三集均高于cuVS进程峰值。活跃分配与进程峰值不可混用，frac.5的额外训练子集可增加峰值。
- 分区正式均值秒（自有f1/Faissf1/cuVS）：SIFT1.238/4.354/2.236；LAION4.013/13.175/6.149；GIST6.997/22.184/10.784。自有/Faiss均20轮，cuVS原生hierarchical100轮；为既定工程配置对照，质量另见CSV。E-means更快，保留展示。
- 公共样式`baseline/stpq/plot_style.py`统一清晰名称、Okabe-Ito颜色+marker/hatch/线型；Ours置前、加粗边框，柱顶标值。8色不能覆盖无限方法，超8时以不同标记/纹理区分。说明`baseline/stpq/PLOT_STYLE.md`。新阶段2与W3报告入口已接入。
- 新图`V100/e2e_final/presentation/`含5数据集分区/完整建库/常驻量/查询与阶段图，local/为三数据集简版；40个分区配置120次正式构建的数据源/hash及原RESULT快照保存。W3新图在`V100/e2e_dedup/presentation/`，严格原始点Pareto，无平滑。所有历史PNG保留。
- 旧`partition_opt/e2e/BUILD_MEMORY.png`的Spherical为自有最多100轮受控实现，未包含Faiss；Warm only为20轮球面热启动、0轮精修、最终各向异性分配，与当前默认spherical_f1不同。新图标题将分区准备（含最终分配/倒排整理）、完整索引构建、活跃峰值、进程峰值和常驻存储分开，不能把分区准备标作纯Clustering Only。

### 2026-12-07：历史分区质量图统一标签重绘

- 用户提供的Recall–扫描量图为`V100/partition_opt/e2e/RECALL_SCAN_ALL_BATCHES.png`。保留旧图，新增`presentation/RECALL_SCAN_ALL_BATCHES.png`；移除SIFT/LAION两条warm-only，使用公共样式与明确名称，保留GIST的CG3/CG5（frac=.25、15 warm+3 refine）。
- 绘图入口`draw/draw_partition_quality_presentation.py`；108个点逐一与原RESULT.json核对，保存绘图CSV及来源SHA256，旧PNG哈希不变。仅重绘，无新性能评测。
- 球面曲线为自有全量、最多100轮历史配置，不能与当前20轮spherical_f1的耗时直接组合。横轴为同一FP16扫描器最终Recall，纵轴为平均扫描量；同Recall下越低表示候选访问成本越低。每条曲线仅4个实测top_c（32/48/64/96），无平滑或外推。当前阶段2A质量数据另存`V100/e2e_final/presentation/PARTITION_QUALITY.csv`。
- 后续按用户要求保持展示版3×2版式，ScaNN只保留Full，去掉GIST CG3/CG5；现图100点与原RESULT核对通过。上一版图及CSV等归档`presentation/with_cg_comparisons/`，当前图路径不变。

### 2026-12-08：只读状态核验与新会话交接

- 最新交接入口为根目录 `HANDOFF_STATE.md`，涵盖冻结方案、数据实体位置、环境、报告入口和待办。此次未停止/重启/新增任何后台实验，也未修改生产代码。
- 主机实时检查：本项目GPU/CPU实验队列均已退出；历史阶段二GPU6 PID286355/288268、W3 GPU7 PID1646915均不存在。GPU6/7空闲，GPU4为其他用户任务；下一会话启动前须重新检查。`/home`约剩4.6GiB，`/`约3.0GiB，主机`/dev/shm`约112GiB可用，RAM available约220GiB；保留下载和缓存。
- 阶段1两文本GO；2A共40配置×3正式构建完成；2B本地26+文本17条独立链路complete，另SIFT FP16 alias及原系统OpenAI1536D unsupported。旧控制文件中的STPQ容量/CAGRA低预算smoke失败已由后续证据解决，不能据此重启全队列。
- W3当前49项完成、2项GIST NeMo失败（K64恢复路由1条标签不一致、K1 Parquet写出cudaErrorIllegalAddress），1396完整配置；SemHash修正版跳过记录完全匹配，NeMo仍复用聚类。文本W3尚未开展。最新结果见 `V100/e2e_dedup/REPORT.md`，部分结果尚未提交，需后续单独审计归档。
- 固定cuVS原生分区的量化—查询联合消融仅完成初步只读接口审计；尚未确认具体网格或正式执行。已发现固定centers/labels底层construct_on_gpu和已有编码导出桥，原生中心无损导出及选簇一致性待核验；如需新增cuVS访问器先向用户确认。

### 2026-12-08：固定 cuVS 原生分区联合消融获批并启动

- 用户已明确批准全部协议：LAION990448/Cohere1M/GIST1M；四方法Ours、K-tiled Full FP16、cuVS RaBitQ individual/fast；13档4/8/16/24/32/48/64/96/128/256/512/1024/2000，8-bit/LUT16；GPU常驻FP32 query→Top10、正反序2warm+3×3；固定分区后1warm+3次独立准备、显存指针去重；允许隔离构建副本中的只读导出接口。协议 `baseline/stpq/fixed_cuvs_partition/PROTOCOL.md`。
- 新实现仅 `baseline/stpq/fixed_cuvs_partition/`；结果 `V100/stpq/fixed_cuvs_partition_ablation/`，分区和独立库留忽略缓存 `.cache/stpq/fixed_cuvs_partition_ablation/`。根生产文件、现有cuVS源码/库未改。使用cuvs_bench_env NVCC12.4编译现有本地26.06源码/库；该环境Python cuvs发行元数据26.4不能当此次实现版本。
- 原生构建只持久保存旋转中心，隔离副本在原生fit/predict后复制原坐标FP32中心和labels；K2000/20轮/max_train256/原生采样seed137。其后各方法无重新聚类。native标签与实际簇成员核对；Ours/FP16采用L2选簇，STPQ保留q·c残差修正，PCA按新分区base-only重训、head/R/local保持冻结。GIST全1M先分区，再共同将10零向量单列按cosine0合并、非零labels不变。
- GPU6/CPU16–23后台串行队列PID1497174已启动；12个方法×维度的小规模正确性检查通过（native固定分区重建的非零ID/距离、独立FP16/尾码评分、零query）；相同零向量的原生L2并列ID允许任意顺序，旧接入检查日志保留。正式完成情况查QUEUE_STATUS/各RESULT，不将启动等同完成。
- LAION原生分区已导出，labels逐位匹配native簇成员，2048样本FP64分配最大差0；Ours/FP16已完成，native测量中。原生旋转L2与Ours原坐标FP32 L2存在少量边界选簇差异，已逐预算全query记录ROUTING_AUDIT，LAION最大约1.49e-6；固定分区一致不代表候选集合逐位相同。最终结果及全网格结论待完成审计。
- 原生individual正反序Recall轻微波动触发了新增的严格相等断言，首队列停止。GPU6上对未修改原生库和隔离库各两预算重复6次的非计时诊断均复现波动（约.02–.05个百分点）；见setup/RECALL_REPEATABILITY.json。恢复阶段二既有的正反序Recall均值，同时保留min/max和双方向是否达标字段；不挑较好方向、不改查询算法/网格/计时。LAION individual完整RAW逐字保留，只补剩余两次准备。失败证据与旧SOURCE_LOCK在attempts/strict_recall_assertion；新后台队列PID1506814继续GPU6，完成状态仍以RESULT为准。

### 2026-12-08：固定 cuVS 原生分区联合消融完成

- `V100/stpq/fixed_cuvs_partition_ablation/QUEUE_STATUS.json`为complete、无未解决失败；12/12方法/数据集流水线、260网格点、1560正反序组均值（4680查询调用）、36次独立准备完成。`FINAL_AUDIT.json`为pass：同分区哈希、原始聚合、严格Pareto、门槛选择、源码锁与原生产/cuVS文件均核验通过，312次GPU监控采样无外来进程。GPU6队列1506814已退出，结束后GPU6/7均0MiB/0%，GPU0–5其他用户占用。
- 门槛LAION/Cohere≥.95、GIST≥.90，各方法取最快达标实测点，不插值且实际Recall不同。LAION1K/10K、Cohere1K/10K、GIST1K的Ours QPS依次340697/662501/245253/360620/365636；相对K-tiled FP16为1.288/1.226/2.374/2.575/3.550×，相对两种native RaBitQ中较快者为3.890/4.917/6.034/7.474/8.892×。20个门槛选中点正反序均达标，支持指定门槛下同分区的量化—查询联合设计优势，不表示全Recall区间均占优。
- LAION/Cohere/GIST的Ours固定分区后准备均值为.184995/.315184/.356310秒（含PCA等）；其中纯编码.146899/.179122/.260052秒。三次均值及标准差、全部方法的准备/编码详见PREPARATION_MEMORY.csv和PREPARATION_TRIALS.csv，不含分区，不忽略波动，不称完整端到端建库时间。
- Ours常驻索引756.795/969.428/1138.087MiB，FP16为982.491/1482.162/1849.820MiB，native8-bit为518.811/771.110/956.936MiB（另保留构建workspace9.809/15.029/16.370MiB）。Ours显存小于FP16、大于native8-bit；指针去重payload不是进程峰值。
- 原生labels与实际簇成员一致，各集2048样本FP64最近中心核验无差；GIST10零向量统一处理。原生旋转FP32与未旋转L2在少量边界有候选簇差异，ROUTING_AUDIT.csv共812个query/budget差异记录（两种编码重复审计），不能声称候选集逐位相同。此前原生Recall波动恢复证据完整保留，既有LAION individual RAW未修改。
- 报告REPORT.md、五面板QPS_RECALL.png均由原始RAW.csv生成严格Pareto，无polished数据/平滑/合成点，无PDF；历史图不变。12项接入正确性和最终全量审计均通过。实现提交1a2f591已推送；本条记录及完整实验产物随后单独提交同步，其他19项既有tracked改动不纳入。

### 2026-12-08：为何快于 cuVS 的归因消融获批并后台启动

- 用户确认E1–E4完整协议、208点网格、无ncu时的逻辑读取量/上下界口径，并明确要求SSH断联不影响后台执行、E4额外用nsys独立采集主要GPU kernel耗时占比与启动次数。GPU6/CPU16–23，正式脱离会话队列PID3995597；结果`V100/stpq/why_faster_than_cuvs/`，代码`baseline/stpq/why_faster_than_cuvs/`。准确状态查QUEUE_STATUS/各RESULT，启动不等于完成。
- 已复核三份原生cuVS分区centers/labels及隔离libfixed.so哈希，与上轮一致；不重新分区，不修改根生产或cuVS核心。E1 LAION/Cohere四方法×六batch48点，固定32/96探针；E2三workload四阶梯×13档156点；E3两数据集QT16/32共4点。GT/计时/冻结参数沿用上轮，方法显示名称遵循本轮用户指定。协议与图表严格区分簇级共享及productive block的有效查询数。
- 独立QT16副本保留候选tile16/Ktile64与WMMA计算顺序，改一warp/16-query分块。36项batch1/16/17/32/33/65×tc4/32×三维度检查全部通过，QT16/QT32/未融合Top-R与Top10相同；正式同一索引也做融合/未融合对照。tc2000延续原未融合容量回退。
- ncu未安装，驱动RmProfilingAdminOnly=0，并非权限拒绝；Nsight Systems2024.6.2接入检查成功，3次调用精确捕获3个GEMM kernel。E4每配置2预热后仅capture3次查询，CUDA profiler API/NVTX边界，profiling不用于完整QPS。rep/sqlite留忽略缓存，导出kernel CSV、源hash及时间占比。
- E4 native按(query,cluster)block，长码筛选依赖动态threshold，未修改核心时给条件读取上下界；Ours按实际route/簇大小/Top-R计主payload源级读取。明确不是DRAM计数器、不是全应用总流量；不编造L2命中率或Tensor活跃率。架构阶梯含表示变化，QT改变warp数/占用，不将全部差值归因于单一机制。

### 2026-12-08：E1–E4归因消融与 Nsight Systems 采集全部完成

- `V100/stpq/why_faster_than_cuvs/QUEUE_STATUS.json`为complete，14/14查询流水线、208点、1248组均值/3744调用完成；6个独立nsys配置/18次捕获查询完成。FINAL_AUDIT为pass：36项QT/融合正确性、分区/库/源码hash、原始聚合、门槛选择、NVTX范围内kernel次数/时长/份额、launch geometry均核验，296次GPU监控无外来进程。后台队列3995597已退出，主机复核GPU6为0MiB/0%，GPU4/7也空闲（后续需复查）。DETACHED_PROCESS.json保存独立SID=PID、PPID1、无终端、stdin=/dev/null与日志证据。
- E2固定Recall门槛下，LAION10K/Cohere10K/GIST1K四级累计加速比（individual=1）为1→4.686→5.401→5.743、1→3.189→7.382→8.203、1→2.509→8.392→8.893。预算分别32/96/64，四方法各自最快达标点恰好相同预算，12点正反序均达标。STPQ相对无量化阶梯为1.152/2.315/3.345×，融合相对未融合为1.063/1.111/1.060×。Ours QPS为662548/360393/365732；实际Recall .95564/.96202/.9117。第一阶同时改变表示与架构，不能宣称纯Tensor-Core独立因果贡献。
- E1固定32/96预算，Ours/individual在LAION由batch1的1.528×到10K的4.914×，Cohere由1.731×到7.533×。10K时平均每访问簇共享160/480 queries，而productive block均值为29.213/30.997；不是同一个指标。小batch不保证原.95门槛（LAION Ours batch1 Recall=.6），仅报告前缀实测。LAION fast batch1反序一组32.999ms/调用明显偏慢，仍完整保留；POINTS/报告给组均值SD及波动标记，不剔除/重测择优。E1与E2是独立测量，原生时延有波动，不能混用较快值拼比率。
- E3 QT32/QT16完整QPS比LAION1.020733、Cohere.995907；Stage1比1.035337/.994596。相同输入的模型头部读取减少1.911951/1.969168×，但没有一致的端到端速度提升；不能将读取模型变化直接写成实测DRAM或相同加速倍率。
- E4 nsys：individual主扫描/簇内选择耗时LAION53.961ms(94.164% kernel时间)、Cohere175.242ms(97.139%)、GIST21.469ms(95.539%)；Ours head+fused分别11.387/22.236/1.787ms。每query总kernel启动Ours55/55/61、individual38/38/44，Ours并非总启动次数更少。主扫描grid blocks为Ours12000/32000/4000（含guard）、native320000/960000/64000；前者64threads/block，后者256。kernel启动次数、thread block数、productive block数区分报告。KERNEL_PHASES按3个NVTX范围拆分扫描前/主扫描/扫描后纯kernel时长，不与CUDA-event interval或wall-clock混为一谈。
- 无ncu，DRAM/L2/Tensor activity均N/A。MEMORY_READ_MODEL仅主payload源级逻辑读取；native动态阈值长码读取给上下界，Ours按实际route/簇大小/TopR计数，排除metadata/heap/routing/写回等。模型有效GB/s不是实测DRAM带宽，保留较宽上界而不编造survivor数量。nsys原始rep/sqlite约7MiB留忽略缓存，导出明细及hash归档。
- REPORT.md、BATCH_SCALING.png、QUERY_SHARING.png、STEP_ABLATION.png、STAGE_TIMES.png、QT_ABLATION.png、MEMORY_READ_MODEL.png、KERNEL_TIME_SHARE.png、KERNEL_LAUNCHES.png完成，使用用户指定五名称与FP16 with K-tiling图注；PNG-only，原始CSV，历史图不变。根生产/cuVS核心未改，原19项tracked未提交工作保留。实现58d7b38已推送，最终结果与报告另提交同步。

### 2026-12-08：固定分区纯量化独立比较完成（含原生 fast 异常诊断）

- 用户完整确认后，GPU6/CPU16–23以独立session后台串行运行；代码仅`baseline/stpq/pure_quant_comparison/`，结果`V100/stpq/pure_quant_comparison/`。15方法/数据集进程、每项1warm+3fresh，共45正式构建完成。队列4182081、额外诊断队列4187435均已退出；完成核验GPU6为0MiB/0%。SOURCE_LOCK与FINAL_AUDIT核验分区、隔离库、生产/cuVS核心源码及原始聚合/显存窗口通过，172次正式GPU监控无外来进程。原19项tracked改动未纳入本任务。
- 三份原生cuVS分区及哈希完全复用；LAION/Cohere/GIST，Dh256/192/160、尾码8bit/group32。OpenAI无分区缓存未纳入。Residual PQ采用已批准4D/256词（2bits/dim）、10万base样本seed100、20轮FP32 Lloyd、空码字保留、GPU分块PyTorch，无OPQ/AVQ；每次从头训练。独立GT作业补全所有测试query的FP32 Top100，TF32关闭，24个query全库FP64边界核验通过，三集与原GT Top10重合率均1.0。配对缓存留忽略目录，hash及原始误差平方和分块CSV完整保存。
- 总准备含共同零向量处理、PCA/码本训练/旋转/编码/布局；编码含已学变换应用，不含训练/布局。查询kernel、LUT16误差、GT与质量评估均不进入准备计时。STPQ完整头尾恢复和head-only分开；native用原生1+7bit、旋转和仿射修正因子；Full FP16实测舍入误差，不再将其标零误差。GIST10个零向量统一按IP0处理。
- STPQ总准备LAION/Cohere/GIST均值.132938/.257413/.363762秒，相对individual准备为2.672/2.458/1.907×；常驻756.795/969.428/1138.087MiB，小于FP16、大于native8bit与PQ2bits/dim。STPQ完整随机RMSE为3.97461e-5/4.17690e-5/1.18154e-5，近邻为3.72825e-5/3.71391e-5/1.10497e-5；近邻均低于individual。GIST随机对FP16更低（9.63611e-6），不能泛称STPQ误差全优。不同表示码率不同，不能解释为等bit预算最优性。
- NVML外部请求10ms采样，仅取构建窗口；每窗至少2样本，最大实际采样间隔159.364ms，可能漏短峰值。主图为3峰值均值±SD，另列max3和Torch活跃峰值；原始时间戳/窗口/缓冲区指针去重明细保存。STPQ进程峰值均值6244/9226/11430MiB，含输入/上下文/池，不是常驻索引显存或瞬时精确峰值。
- **重要观测：native fast存在原生输出不一致。** 正式LAION第3次、Cohere前2次、GIST后2次近邻RMSE出现大有限异常；所有重复原样保留。额外非计时6次fresh×3数据集、全base自距离检查复现LAION7/Cohere2/GIST3个row/rebuild的自IP误差>.01；独立FP64原始码/残差因子公式核验发现存储因子不一致。证据diagnostics各CSV/RESULT；不得将这些异常直接宣传为RaBitQ算法固有精度差。原异常索引已释放，额外诊断不能证明每个历史触发点。源码中blockReduceSumdup反复共享归约无末端barrier是候选原因，未经修改验证；本任务没有改cuVS核心或修复该问题。
- 三张QUANT_COMPARISON.png与REPORT/SUMMARY/TRIALS及全部原始CSV完成；两前面板log轴，其余线性，统一五方法名称/高对比颜色/数值/3重复误差棒。SD大于均值时log图下误差棒截到正数，真实SD保留表格。FINAL_AUDIT的pass仅指测量完整性/来源，不是native fast编码正确性认证。首轮记录器重复trial字段失败已保存在attempts/record_writer_duplicate_trial，修复后只重跑未完成LAION Ours，未择优替换结果。

### 2026-12-08：实验交付展示偏好

- 用户要求今后每次实验完成后，主动逐张列出本次生成结果图的完整路径（提供可点击链接），并说明每张图的实验结论；不能仅给结果目录或REPORT入口。结论应对应原始CSV，区分时间、误差、常驻量与采样峰值，明确实际异常与比较适用范围。本次纯量化图为LAION/COHERE/GIST各自QUANT_COMPARISON.png。

### 2026-12-09：纯量化结果按指标跨数据集重绘

- 按用户要求，新增`V100/stpq/pure_quant_comparison/presentation/QUANTIZATION_TIME.png`、`QUANTIZATION_MEMORY.png`、`QUANTIZATION_ERROR.png`三图；每图三列LAION/Cohere/GIST，两排分别总准备/编码、常驻索引/NVML构建进程峰值、随机/近邻RMSE。独立绘图入口`draw/draw_pure_quant_comparison_presentation.py`，仅CPU重绘，无新实验、无生产/cuVS代码或旧图修改。
- 本组主图去掉Full FP16（历史无量化参考数据保留）。横轴直接显示完整分行方法名，不再出现see legend；STPQ蓝色、PQ绿色、cuVS RaBitQ individual/fast采用深浅橙色。柱顶统一两位小数；RMSE使用×10⁻⁵单位防止小值舍入成0.00，仅显示舍入，不改原始数据。
- 36次正式重复聚合成72根柱，均值和样本SD逐项与冻结SUMMARY核对；199个既有产物hash保持不变。验证、绘图值与来源hash保存在presentation/VALIDATION.json、PLOTTED_VALUES.csv、SOURCES.json。PNG-only，时间/误差每行共享对数轴、显存线性轴；原生fast异常及全部重复保留，非正下误差界截于正轴下限并明确注明。
- 图结论：STPQ总准备相对individual为2.67/2.46/1.91×，PQ本实现准备最慢；PQ常驻最小，STPQ常驻高于RaBitQ但采样进程峰值更低；STPQ近邻RMSE相对individual低64.42%/34.79%/70.71%。不同码率及fast原生输出异常的适用范围仍见原报告。后续交付继续逐图给出完整路径与结论。

### 2026-12-11：P0.6b 离线 Stage 1 核查完成，三集获得 P1 数值候选

- 前置 P0.6 已完成并提交 `51fd5ce`：159 主网格、12 消融/β精度记录、3 个最优点召回核查。三集有等常驻存储下近邻 RMSE 更低的点，但当时核查的最优点损失为 LAION 7.876、Cohere 1.345、GIST 0.520 pp，未达 0.20 pp；这不代表其他通过配置也已测召回。原产物 `V100/stpq/equal_bit_p06/` 保持不变。
- P0.6b 用户明确确认 8 配置/60 点：Cohere/GIST 各最大 head 的两个最低 RMSE 点加旧最优点；LAION 两个 B 点统一前 256D 粗排。LAION/Cohere 的 (R,local_k) 为 (128,32)/(256,32)/(256,64)，GIST 为 (64,16)/(128,16)/(128,32)/(256,16)/(256,64)，各 β_head off/on；top_c 固定32/96/64，全10K/10K/1K查询。仅恢复这8个表示，未重跑159点量化网格，无QPS或CUDA修改。
- Stage 1 在簇内截断前加入 FP16 β_head=<c,r−r̂_head>，按实际解码后 FP16 head 计算；Stage 2 重算完整 FP32 量化内积，仅加入 FP16 β_total，不携带 β_head。两 β 共4B/非零向量，与P0.6 FP32 β存储完全相同，旧码字/scale/变换/配对哈希逐项复现。完整近邻 RMSE 重新核验，不能宣称 FP16 β 逐位无损。
- 已完成 GPU6/CPU16–23 独立session后台串行运行（队列2678065）；60点全部完成，40点通过三项门槛（LAION6/12、Cohere9/18、GIST25/30）。CPU/GPU oracle、最大local_k前缀复用、β恒等式与零向量测试通过；旧Cohere/GIST粗排候选哈希精确复现；8配置全量原始SSE、常驻清单和60点CSV逐项审计通过，218次监控无其他GPU进程。结束核查GPU6为0MiB/0%，本实验进程均退出。
- 按通过点中最小R、最小local_k、最小召回损失推荐：LAION `128D10b+128D8b+256D7b`，β_head on，32/256/32，514.99MiB、Neighbor/native0.78868、Recall0.95833、损失0.181pp；Cohere `H192 FP16+M192 8b+F384 4b`，on，96/128/32，763.43MiB、0.52026、Recall0.96654、损失0.063pp；GIST `H160 FP16+M448 8b+F352 4b`，on，64/64/16，934.00MiB、0.42055、Recall0.91230、损失0.170pp。三集具备本轮P1离线数值条件，未启动P1，未验证在线解码/融合kernel或QPS。
- β对固定配置的增益与增加head/R/local_k的增益分开报告。GIST近邻RMSE最小点并非最佳召回点；候选改变后推荐点Stage2净损失为0.150/0.097/0.080pp，不沿用P0.6的0.066–0.078pp。Full FP16为近似评分参考，不是精确路由内召回上界，个别负损失保留。P0.6的Stage1占损失比为99.0%/95.1%/86.5%，GIST不满足“95%以上”。
- 新代码 `baseline/stpq/equal_bit_p06b/`；报告与全部CSV/审计 `V100/stpq/equal_bit_p06b/REPORT.md`、`RECALL_RESULTS.csv`、`P1_CANDIDATES.csv`、`BETA_HEAD_EFFECTS.csv`、`AUDIT.json`。本轮极简核查未新增PNG，历史图不改；禁止将离线通过或推荐排序解读为速度优势。生产、cuVS、现有CUDA及既有实验结果保护哈希不变，其他19项既有tracked改动保留。

### 2026-12-12：P1-A 等显存三段式 CUDA v3 完成

- 用户确认两集全查询、13档tc（4/8/16/24/32/48/64/96/128/256/512/1024/2000）、每方向2warm+3组×3同步wall-clock，取正反序6个组均值的中位数；GPU FP32 query→GPU原始Top10 IDs。历史cuVS individual/STPQ v2/K-tiled Full FP16仅从原RAW重聚合相同中位数，不重跑；这是跨时间归档比较，非同期交错测速。
- 新代码 `baseline/stpq/tri_tier_v3/`，结果 `V100/stpq/p1a_tri_tier_gpu/`。恢复 P0.6b 同分区和P′/码字/scale/β，不重新聚类。Stage1保留原FP16 WMMA/FP32累加，仅在local_k选择前加FP16 β_head；Stage2保留共享堆、uint8 midrise256+uint4 midrise16、逐段FP32 scale、FP32尾查询。tc2000扩展同一共享堆到32KiB动态共享内存；无旧代码修改。
- 精度必须实测：Cohere H192/M192/F384 主点96/128/32采用原FP16 β_delta，Recall0.96651，较P0.6b0.96654低0.003pp；GIST H160/M448/F352 主点64/64/16原delta及仅直接抵消均0.91190，低0.040pp未达0.02pp门槛，因此按用户预批准增加FP32头部查询舍入补偿，并用FP16 β_head/β_total直接抵消，最终Recall0.91230与离线一致。三个模式证据均保留；Cohere不启用补偿。两模式始终只存两份FP16 β（4B/vec）。
- 去重实际GPU storage：Cohere763.434696MiB≤native771.109863，GIST934.002689MiB≤native956.936417；分别较旧v2少约21.25%/17.93%。主点/固定Recall门槛（.95/.90）最快点恰为96/64：v3 QPS338241.59/331620.52；相对native individual7.412×/8.059×，相对旧v2 0.938×/0.907×，相对Full FP16 2.415×/3.224×。各方法实际Recall不同，无插值，不称严格等Recall或普遍速度优势。
- 主点独立CUDA event阶段中位数（preprocess/coarse/routing/stage1/merge_rerank，ms）：Cohere0.914432/3.712000/0.224256/19.399679/5.296128；GIST0.183296/0.537600/0.038912/1.664000/0.609280。Stage1占65.66%/54.86%，融合精排等占17.92%/20.09%；β on/off Stage1差0.900095/0.104448ms，含候选选择变化与波动，不是纯指令成本，不能把event中位数之和当wall-clock QPS。
- GPU1/CPU16–23独占后台串行，队列3462711；26新点/156原始组/468正式调用完成，含78历史点共104点。CUDA scalar oracle、4-bit布局、部分32query tile和2000簇堆检查，全量TopR分数公式核对、存储字节、raw中位数、strict Pareto、输入/源/旧结果SHA审计全部pass；173次监控无外来GPU进程。结束GPU1为0MiB/0%，本任务进程退出。生产、cuVS、旧CUDA和旧实验结果不变，其他19项tracked改动保留。
- 图 `V100/stpq/p1a_tri_tier_gpu/P1A_RECALL_QPS.png`：四方法严格Pareto实测点，等显存v3主点显著快于归档native，略慢于存储更大的旧v2；全Recall区域不保证占优。图注明历史raw中位数与FP16 K-tiling，仅PNG。报告/原始数据：REPORT.md、BENCH_RESULTS.csv、STAGE_BREAKDOWN.csv、TARGET_QPS.csv、AUDIT.json。两集显存/精度/目标门槛速度支持进入P1-B实现验证，未自动启动P1-B，不能外推LAION的在线解码成本。

### 2026-12-12：P1-B LAION 存储–计算解耦 CUDA v3 完成

- 用户明确沿用 P1-A 协议：LAION990448×512 / 10K查询，13档tc（4/8/16/24/32/48/64/96/128/256/512/1024/2000）、R256/local32，另测tc32/R128/local32；正反序各2warm+3组×3同步wall-clock，取6个组均值中位数。GPU FP32query→GPU原始Top10 IDs。历史cuVS individual/旧v2/K-tiled Full FP16从原RAW重聚合，不重跑。
- 独立代码 `baseline/stpq/decoupled_sc_v3/`，结果 `V100/stpq/p1b_laion_sc_gpu/`。复用P0.6b的 `128D10b+128D8b+256D7b` 分区/P′/码字/scale/β并逐项核验SHA。Stage1在片上将10/8-bit前256D解码为FP16共享tile，保留32-query WMMA；没有常驻展开head。Stage2共享堆扩到R256、tc2000，逐warp解包7-bit远尾，FP32尾查询。tc4只有至多128局部候选，R256其余位置无效填充。
- 实际去重常驻540002500B=514.986515MiB≤native518.810547MiB，相对旧v2的756.795MiB少31.95%。主点32/256/32采用原FP16 beta_delta，Recall0.95834，与离线0.95833差+0.001pp；相对同分区Full FP16 0.96014损失0.180pp。无需额外补偿。直接β抵消/头部查询与解码双舍入补偿诊断分别0.95835/0.95833；全部分数公式核验最大误差1.1921e-7。两份FP16 β始终合计4B/vec。
- 主点及Recall≥.95最快点为tc32：QPS427144.81，相对历史cuVS individual163040.26为2.620×，相对旧v2662474.82为0.645×，相对Full FP16540497.44为0.790×。显存与精度合格，并快于归档cuVS，但速度未达到旧v2/FP16；不能宣称全面加速。R128点QPS512682.98、Recall0.95713，速度高20.03%，但相对FP16损失0.301pp，超过0.20pp参考线。新主点R256与旧v2R128不同，不作为纯架构单因素结论。
- 主点独立event阶段中位数ms为preprocess0.449536/coarse2.856960/routing0.089088/stage112.149760/merge_rerank7.868416；后两项占51.89%/33.61%。β on/off Stage1差0.380928ms含选择路径与波动。独立Stage1压缩在线解码/预展开FP16为12.713984/9.305600ms（1.366×、差3.408384ms），两者分数与候选逐位一致；差值包含读取/缓存/解包，非单独位移指令成本。预展开head仅在全部正式QPS完成后的诊断中临时分配，不混入部署索引或QPS。
- GPU1/CPU16–23独占后台队列3502443，单元测试3502521、LAION3505452均结束；14新点/84原始组/252正式调用完成，含39历史点共53记录。10/8/7-bit布局、WMMA oracle、R256后半候选、部分tile、tc2000/不足候选检查通过；188次监控无外来GPU进程；结束GPU1=0MiB/0%。原始中位数、严格Pareto、存储、全量精度、源/历史结果hash审计pass；生产/cuVS/tri_tier_v3/旧结果不变，其他19项tracked修改保留。
- 报告 `V100/stpq/p1b_laion_sc_gpu/REPORT.md`，原始LAION/RAW.csv、BENCH_RESULTS.csv、STAGE_BREAKDOWN.csv、MAIN_POINT_COMPARISON.csv、UNPACK_DIAGNOSTIC.csv、AUDIT.json。图 `P1B_LAION_RECALL_QPS.png`：等显存v3在主门槛快于历史cuVS，慢于更大存储的旧v2/FP16，未保证所有Recall区间占优；严格Pareto实测点，无polished/插值/PDF。测量完成后仅补报告结论，AUDIT保留测量时与交付时两份源hash。

### 2026-12-12：P2-A 特征值分配器与三集同卡交错校验完成

- 用户确认默认η=.70，敏感性.65/.75，三段正的32维倍数；c(b)只用seed100的8192×256D标准高斯、41档rho/.55–1及LS scale一次标定。独立allocator进程仅接受底库PCA特征值与存储计数/上限，文件访问钩子禁止其他输入（query路径拒绝单测通过）；SELECTION_LOCK先生成，之后才查询可见验证，未重新选型。代码 `baseline/stpq/p2a_validation/`，结果 `V100/stpq/p2a_validation/`。
- c(4/7/8/10)=2.72201063/3.10609236/3.13951821/3.14060235。A=(16,8,4)必须满足谱能量/显存且理论失真低于同模型均匀8bit，否则回退B=(10,8,7)。三集及三档η均选B：LAION32/448/32、Cohere224/128/416、GIST224/320/416；Stage1维度480/352/544、谱能量.99328/.97286/.97685；默认单次CPU求解.548/1.359/2.240ms，不含PCA/标定/编码/验证。
- 9个选型仅3个唯一新表示，各补1次离线全量召回，无159点网格重跑。两FP16 β合计4B/vec，完整库存518.764774/771.064091/956.890644MiB均≤native上限；Neighbor RMSE8.30914e-5/2.39927e-5/1.54681e-5，分别为native.79304/.42124/.41002。Recall.96206/.96823/.91370，相对同分区FP16参考损失−.192/−.106/.030pp，三集通过本轮离线参考门槛。Full FP16是FP16操作数评分参考，非FP32精确上界，负损失保留。
- 相对P0.6b人工推荐，自动点Recall提升.373/.169/.140pp；Neighbor RMSE比1.0055/.8097/.9750，实际多用3.778/7.629/22.888MiB，同预算上限不等于实际字节完全相等。模型没有查询泄漏，但没有显式计算成本或β/查询方向/段长模型；全选B未复现人工A，三档η未成为最优点活跃约束。自动Stage1维度都超过既有256D内核上限，只有离线验证，不可套用旧P1的QPS，也不作为独立留出集泛化证明。
- Task2按用户确认，每集单进程保留既有P1 v3、native individual、K-tiled FP16三索引，A-B-C-C-B-A×3轮，每时段2warm+3同步wall-clock调用，每方法6组均值取中位数；固定主预算LAION32/256/32、Cohere96/128/32、GIST64/64/16与10K/10K/1K查询。GPU FP32 query→GPU原始Top10 IDs，排除建库/JIT/初始传输。自动配置未替换P1配置。
- 同卡同日交错v3 QPS为427484.43/337591.11/331233.96；相对native为4.066/6.223/8.129×，相对FP16为.792/2.409/3.228×。v3 Recall与P1完全一致，三方法常驻字节与历史一致；v3 QPS历史偏差+.080%/−.192%/−.117%，native偏差−35.52%/+18.88%/−.98%。不要把新native比值直接称消除了全部波动的普适加速常数。
- 尤其LAION native六组59.899–148.242ms，正序中位59.917ms/反序146.501ms；对应方向内加速2.562×/6.262×，合并中位比4.066×。GIST native也保留24.529–110.063ms范围和Recall.9107–.9115波动。未删离群值、未择优方向、未修改核心；方向统计与历史差异完整保存，未定位机制，不将全部偏差归因于跨时间漂移。
- GPU1/CPU16–23后台队列3709355；3个离线worker和3个benchmark worker全部结束，54原始组/162正式调用完成，同一Asia/Taipei日期2026-12-12，417次GPU监控无外来进程。结束GPU1=0MiB/0%。分配器确定性复核、完整显存模型、原始SSE/RMSE、交错顺序/时间中位数/方向范围、输入/源码/既有结果hash审计pass。原生产/cuVS/P1代码/历史结果及他人19项tracked修改保留；仅完成后补报告和CPU审计，测量时源hash另存。
- 交付 `REPORT.md`、`AUTO_ALLOCATOR_RESULTS.csv`、`INTERLEAVED_MAIN_BENCH.csv`、`AUDIT.json`、`DELIVERY_CHECKS.json`；allocator/保存选型锁与访问审计，offline/保存三点验证及SSE，interleaved/保存54组原始数据与索引库存。本轮为表格验证，未新增PNG，旧图不变。

### 2026-12-13：P2-B 大批量语义去重与分区消融完成

- 独立代码 baseline/e2e_dedup_v3，结果 V100/e2e_dedup_v3；GPU1独占后台串行，主存query→主存flags/retained/witness，含FP64余弦复核。每方向2warm+5formal，10次中位数/IQR；仅Q1000/10000，GIST仅1000。P1等存储v3搭配GPU球面K2000，R/top_c网格见PROTOCOL.md。
- Cohere全库100亿对FP64扫描后预先锁定tau=.925/.95：10K query重复率21.48%/4.70%，重复对6940/733。阈值独立于方法表现；历史LAION tau.90/GIST tau.90/.95保持原口径。
- LAION/GIST指定NeMo/SemHash归档点原样复用；Cohere完整新测。旧GIST USearch图未持久化，经用户同意新建保存同一图，在此图上测原64点和扩展9点；严格同图补测收益与归档/新测联合Pareto分开报告。
- 分区消融仅更换球面与cuVS欧氏分区，保持位宽/量化方法/核/L2路由与搜索预算相同，每分区独立base-only PCA。cuVS使用原生默认公共采样/fit/predict路径，新分区做FP64分配核验并封存哈希，全网格固定。原生重复构建也无法复现旧缓存（已对齐簇编号诊断），故不把新分区称历史分区；未修改cuVS。
- 索引字节与含原始FP32复核底库的完整GPU去重字节分列；SemHash CPU图/向量、NeMo CPU向量与GPU质心另列，不能把CPU基线零GPU占用称零存储。历史基线跨时间，不声称同日交错消除漂移。
- 审计通过：10060次正式新调用、1314个归档/新聚合点、152个严格Pareto点；保护文件5874个未改变，GPU已释放。未达标门槛不插值、不外推比值。
- 图：V100/e2e_dedup_v3/LAION_QPS_RECALL.png、COHERE_QPS_RECALL.png、GIST_QPS_RECALL.png。核心表TARGET_COMPARISON.csv、BUILD_COMPARISON.csv、PARTITION_ABLATION.csv；完整结论见REPORT.md。
- LAION Q10000 tau0.9 recall>=.95：Ours QPS=634761.0001704483；相对NeMo=185.61674946481259，相对SemHash=71.77315037179913。
- COHERE Q10000 tau0.925 recall>=.95：Ours QPS=489789.00139689574；相对NeMo=7261.076921874263，相对SemHash=47.413471927532484。
- COHERE Q10000 tau0.95 recall>=.95：Ours QPS=471363.31853892416；相对NeMo=1675.2060564907833，相对SemHash=41.54312651074054。
- GIST Q1000 tau0.9 recall>=.95：Ours QPS=245725.6313694986；相对NeMo=2119.1250046985733，相对SemHash=249.8214765379438。
- GIST Q1000 tau0.95 recall>=.95：Ours QPS=250751.72354444084；相对NeMo=11436.267639306632，相对SemHash=47.40186010737977。
- 分区消融105点：LAION球面−cuVS召回差−.223至+.134pp，无一致优势；Cohere小预算收益明显（tc4/R32：.94879→.95484），但两集同预算QPS均无一致提升。球面/cuVS分区时间为4.35/1.03秒、6.07/1.45秒，不能将整体流程大倍率归因于球面分区。
- Cohere NeMo14个K全部完成，无预检跳过；完整流程大倍率包含NeMo保留的S–S计算及SemHash CPU执行差异，不代表纯GPU kernel加速。GIST tau.95新图原64点最高召回.963636，扩展9点后1.0；归档NeMo未达.98，保持N/A。K4000构建被外来GPU进程中断一次（无正式观测），重建后完成；中断与原生分区哈希检查失败证据均保留。

### 2026-12-13：P3-A CUDA 球面分区消融完成

- 独立代码 baseline/spherical_cuda，结果 V100/spherical_cuda_p3a；用户确认27配置（24主配置+3个frac1 FP32异步诊断）、各2warm+3formal、严格20轮K2000/seed100与frac1/.5。GPU1独占后台串行，81次正式构建及27次独立分项profile完成；原生产/partition_opt/历史结果未修改。
- cuBLAS使用FP16输入/FP32输出累加；WMMA分配32样本/CTA、128中心tile，分数仅寄存器/共享内存，不落盘[B,K]；中心更新用GPU排序/CSR、8路分段FP32归约与归一化/FP16投影。定长直方图避免bincount动态大小同步。FP32异步档区分去同步/定长计数与混合精度收益。
- 计时GPU FP32输入→全量最终标签/中心/CSR，含采样初始化转换，不含上传JIT/质量核查；三次中位数及样本SD。分项图为独立instrumented build；CPU float等待含GPU执行，不能重复相加，剩余开销估计不冒充纯同步成本。
- 审计：原始统计/输入与源码hash/CSR/有限值/独占记录通过，GPU已释放。v3质量门禁为 fail，失败记录 5 条；速度结果不能替代质量验收。共用Full FP16扫描器、L2路由、全量10K/10K/1K query及tc32/96/64，比较同frac同trial基线，目标差≤1e-3、Recall绝对差≤.05pp。
- 外部归档Faiss20轮、E-means5epochs、cuVS hierarchical100明确分开。原生默认20轮只有P2-B fit/predict时间，没有独立CSR，无法拼造同边界总构建时间；默认项单列、不混称100轮分区。归档跨时间与训练配置差异保留。
- 图：V100/spherical_cuda_p3a/CUDA_ABLATION_BREAKDOWN.png 与 BUILD_TIME_COMPARISON.png；表STAGE_BREAKDOWN/QUALITY_CHECK/ABLATION/BASELINE_COMPARISON.csv；NVML进程采样峰值和Torch活跃峰值分别报告。
- LAION frac=1.0：v3中位构建 9.5552s，相对FP32 0.420×，最大Recall绝对差 0.052pp，质量通过=False。
- LAION frac=0.5：v3中位构建 5.0350s，相对FP32 0.425×，最大Recall绝对差 0.014pp，质量通过=True。
- COHERE frac=1.0：v3中位构建 15.4128s，相对FP32 0.372×，最大Recall绝对差 0.033pp，质量通过=True。
- COHERE frac=0.5：v3中位构建 8.1026s，相对FP32 0.373×，最大Recall绝对差 0.009pp，质量通过=True。
- GIST frac=1.0：v3中位构建 19.2353s，相对FP32 0.367×，最大Recall绝对差 0.150pp，质量通过=False。
- GIST frac=0.5：v3中位构建 10.1125s，相对FP32 0.369×，最大Recall绝对差 0.100pp，质量通过=False。

### 2026-12-13：P3-B cuBLAS 混合 CUDA 球面分区消融完成

- 独立代码 baseline/spherical_cuda_p3b，结果 V100/spherical_cuda_p3b；用户确认24配置、各2完整预热+3正式构建，另24独立分项；GPU1完成LAION frac1四档；经用户确认其余20配置转GPU6，各组同卡独占后台串行，K2000/seed100/严格20轮、frac1/.5。旧生产/P3-A/partition_opt/历史结果保护hash不变。
- LAION b2纯底库构建预选B4096/8192后统一锁定B=8192，不读取query/GT。b0保留cuBLAS，b1接8路CUDA中心更新，b2复用分数缓冲并float4 warp argmax原地写回，b3双流双缓冲。源/输入哈希、CSR/有限值、完整b2/b3分区一致、memcheck/synccheck、实际GPU时间线与原始统计审计通过，GPU已释放。
- 正式GPU FP32输入到最终全量标签/CSR含初始化转换，排除上传JIT质量。GEMM和argmax流内事件和与联合跨度分别报告，重叠不可叠加；正式计时不加细粒度事件。FP32参考复用P3-A同frac/trial；FP32async仅frac1，.5缺失明确标注；Recall有符号差保留，±.05pp仅参考，无删点。
- 外部Faiss20轮、E-means5epochs、cuVS hierarchical100保留原配置/来源；native default20缺独立CSR，仅列fit/predict不伪造总时间。历史比较不称同日同质量优势。
- 图：V100/spherical_cuda_p3b/P3B_ABLATION_BREAKDOWN.png、P3B_BUILD_TIME_COMPARISON.png；REPORT/ABLATION/FORMAL_TRIALS/QUALITY_CHECK/STAGE_BREAKDOWN/BASELINE_COMPARISON/AUDIT含所有观察与限制。
- LAION frac=1.0：b3 0.9904s，相对归档FP32 4.049×，相对同轮b0 1.125×，相对历史E-means 1.552×；Recall差 +0.041至+0.052pp。
- LAION frac=0.5：b3 0.5534s，相对归档FP32 3.867×，相对同轮b0 1.105×，相对历史E-means 2.777×；Recall差 -0.014至+0.007pp。
- COHERE frac=1.0：b3 1.3158s，相对归档FP32 4.356×，相对同轮b0 1.167×，相对历史E-means 1.678×；Recall差 -0.033至-0.014pp。
- COHERE frac=0.5：b3 0.7304s，相对归档FP32 4.139×，相对同轮b0 1.136×，相对历史E-means 3.023×；Recall差 -0.009至+0.001pp。
- GIST frac=1.0：b3 1.5663s，相对归档FP32 4.507×，相对同轮b0 1.180×，相对历史E-means 1.739×；Recall差 -0.150至-0.070pp。
- GIST frac=0.5：b3 0.8610s，相对归档FP32 4.332×，相对同轮b0 1.160×，相对历史E-means 3.163×；Recall差 -0.100至+0.020pp。

### 2026-12-13：P3-B 分区质量/时间两图更新（LAION / GIST）

- 用户确认不再补 SIFT，质量主图只更新全量 Ours，半采样另表。代码 `baseline/spherical_cuda_p3b_refresh/`，结果 `V100/spherical_cuda_p3b_refresh/`。复用 P3-B b3 第3次正式构建的全量/半采样缓存，中心/标签及 base/query/GT SHA 核验；无重新训练、构建计时或QPS。GPU6独占后台完成24个质量点后释放。
- 严格沿用旧质量图的 FP32 内积路由、全维 FP16 K-tiled 扫描器（不使用STPQ/PQ/RaBitQ）、精确Top10 GT，LAION Q1K/10K、GIST Q1K，top_c32/48/64/96。区别于P3-B原审计的L2路由，不能移用旧Recall。扫描数为各query选中簇的实际向量数之和再平均；保存整数总数/FP64均值，不含tile填充，不是DRAM计数。
- 新全量20轮 vs 旧最多100轮，同预算Recall差LAION −.090至+.010pp、GIST −.640至+.140pp；GIST tc32/48/64分别−.640/−.630/−.430pp，tc96+.140pp。不能宣称质量完全不变或将变化单独归因于CUDA。半采样vs新全量LAION −.310至0pp、GIST −.220至−.090pp，单列HALF_QUALITY.csv/md。
- 时间图沿用均值±样本SD，原始P3-B三次重聚合：LAION全量 .995404±.014675s、半采样 .553128±.002377s；GIST全量1.560164±.011028s、半采样.859299±.008829s。相对历史E-means均值比1.545/2.780/2.219/4.028×；不能混用此前中位数比1.55–3.16×。GIST E-means均值3.461371s、SD1.282103s，统计量差异明显。
- 主图60个真实点（12新全量+48历史）均为各方法严格Pareto点，12历史时间柱不变，保护hash核验通过，旧图保留。图 `RECALL_SCAN_ALL_BATCHES.png` 与 `PARTITION_TIME.png`；报告明确外部两图配置并非全部成对（Full ScaNN质量 vs CG3时间）、历史跨时间/迭代差异，不称同质量同轮数加速。

### 2026-12-14：CPU base-only 位宽模板消融完成

- 用户指定新代码 `baseline/stpq/template_ablation/`、结果 `V100/stpq/template_ablation/`；全程NumPy CPU，4核/nice10后台运行，CUDA_VISIBLE_DEVICES为空，不导入torch/cupy、不访问GPU。文件open白名单仅允许特征谱/来源/选型锁、冻结allocator源码和base/partition/PCA缓存，query/GT/device拒绝自检通过；P2-A代码和结果不改动。
- 高斯seed100/8192×256/41档rho扩至2–15bit（14/15bit int32），4/7/8/10bit标定常数与历史精确相等；16bit理论零误差无scale，实测FP16舍入计入。三集×η.65/.70/.75 P2-A选型精确复现。全部正32维切分、严格递减2/3段整数位宽，独立重算137879个显存可行点的目标/常驻字节和无约束最小值；这不是任意逐维位宽的全局最优。
- 默认η=.70三集都选Mode B 10/8/7：LAION32/448/32、Cohere224/128/416、GIST224/320/416。相对均匀8bit理论误差.770132/.284442/.259022；相对无η三段理论最优差7.48665%/14.51764%/0%，捕获降误差81.07961%/95.20244%/100%。LAION无约束为9/8/7(96/352/64)，Cohere10/9/7(96/256/416)，GIST等于Ours；三集hm最优均等于no_eta最优。
- 每集10000条非零base残差seed100、冻结PCA与段内QR(seed100+段号)，方案在实测前锁定，真实整数紧凑打包/解包、FP32 LS重构，原坐标FP64 SSE/energy。23个唯一配置、29个标签记录。Ours实测相对均匀8bit为.730144/.230930/.219074；相对理论选出的hm无约束点实测差17.435%/10.156%/0%，不是对全候选真实MSE求得的全局最优。Mode A在LAION不可行，Cohere/GIST实测分别是Uniform8的2.346/1.733倍，不能用此误差实验单独证明保留FP16 Mode A的必要性。
- 10/8/7相对9/8/7实测误差变化LAION+17.44%、Cohere−12.73%、GIST−23.42%；相对12/8/6三集分别低22.16%/39.42%/33.73%。Cohere10/8/6也优于10/8/7，必须保留反例。同h能量约束下全三段相对最佳两段理论降误差5.22%/18.32%/26.71%；hm还放宽粗排结构，不能作为纯增加第三段收益。
- 理论/实测Spearman .8571/.9833/1，Pearson .9106/.9975/.9952，去重配置；成对排序一致率85.71%/97.22%/100%。只证明代理的有限排序有效性，不等于检索Recall/IP RMSE或GPU效率。样本可能与PCA训练样本重叠，仅一个旋转种子，不称独立泛化/统计显著。
- 交付RESULTS.json、SUMMARY.csv、REPORT.md、TEMPLATE_OPTIMALITY.png，另有完整FEASIBLE_GRID.csv.gz、THEORY_LOCK、三集EVAL_LOCK、AUDIT和GRID_AUDIT。图同时列理论与实测各自相对Uniform8误差，展示两模板的可量化取舍而非普遍最优。启动缺SciPy/ZIP延迟导入被白名单拦截的日志保留，改用NumPy相关系数并预加载标准库，未放宽数据白名单。

### 2026-12-16：STPQ v3 QPS 曲线连线与量化补测准备

- 用户要求补齐v3量化时间/显存/误差并将既有P1两图连线。独立脚本 `baseline/stpq/v3_quant_comparison/plots.py` 已更新 `V100/stpq/p1a_tri_tier_gpu/P1A_RECALL_QPS.png` 与 `V100/stpq/p1b_laion_sc_gpu/P1B_LAION_RECALL_QPS.png`；原散点图在新结果目录 `V100/stpq/v3_quant_comparison/archived_figures/` 字节不变备份。
- 新增 `V100/stpq/v3_quant_comparison/QPS_RECALL.png`，三集只比较Ours v3与cuVS individual。原4方法×三集156个严格Pareto点的数值和来源raw SHA保持不变，连接相邻观测点无平滑/合成点；没有将P2-A交错主点混入旧曲线。
- 新鲜量化补测尚待用户明确确认新协议（每方法1warm+3fresh、固定cuVS分区、每次重学PCA/旋转、只比v3与individual；最终存储表示FP32内积误差另附CUDA舍入诊断）。当前只完成CPU绘图，未启动GPU任务；PROTOCOL.md/README明确pending状态。现有v3恢复缓存入口不能用于fresh quantization计时。


### 2026-12-16：冻结 STPQ v3 纯量化四方法新鲜构建对比完成

- 独立代码 `baseline/stpq/pure_quant_comparison_v3/`、结果 `V100/stpq/pure_quant_comparison_v3/`。用户明确授权四方法（冻结v3、cuVS individual、4D/256质心Residual PQ、Full FP16）、三集、每方法1完整warm+3fresh。GPU6同卡独占后台串行12方法进程、36正式构建，完成释放；历史代码/结果保护hash不变，原始输入/分区/pair哈希和36次SSE统计审计通过。
- 每次新拟合base-only 100K/seed100 FP64二阶矩PCA、QR旋转、41档截断FP32 LS真打包及双beta；无模型缓存恢复。按用户指定部署主点LAION10/8/7(128/128/256)、Cohere16/8/4(192/192/384)、GIST16/8/4(160/448/352)。重新运行P2-A自动分配器并计入耗时，但推荐仍为三集B(32/448/32、224/128/416、224/320/416)，明确冻结配置覆盖自动推荐，不伪称自动产生部署切分。
- LAION/Cohere存FP16 beta_head+delta；GIST保持P1-A精度修复后的head+total。完整存储表示FP32估计内积、FP64 SSE，另列直接total-beta参考与FP16操作数诊断。三集新Pstar SHA与P1完全相同；常驻540002500/800519300/979372804字节精确一致，GIST10零向量估计严格0。
- 负结果：v3总准备均值6.727824/6.250762/8.145963s，individual新测.359985/.520175/.678524s；individual/v3=.053507/.083218/.083296×，即v3耗时18.69/12.02/12.01倍。旧v2快速maxabs准备时间不能代表新v3。残差投影+41档选码/打包占94.58/94.00/94.14%，双beta占4.66/4.87/4.65%，当前PyTorch参考编码器需要进一步优化；本结果不能推翻或替代查询QPS结果。
- v3常驻514.9865/763.4347/934.0027MiB，individual518.8105/771.1099/956.9364MiB。主近邻RMSE8.264945e-5/2.967092e-5/1.586539e-5，为individual的.788820/.520933/.420554；直接total-beta参考复现P0.6b（delta舍入差单列）。三集NVML采样峰值均值6246/9230/11430MiB vs native6842/10099.333/12463.333MiB。峰值含输入/context/pool，10ms采样可能漏瞬态，Torch活跃峰值另列。
- REPORT/SUMMARY/RESULTS/AUDIT、36次TRIALS及逐块SSE/指针清单/原始NVML采样齐全。图 `LAION/QUANT_COMPARISON_V3.png`、`COHERE/QUANT_COMPARISON_V3.png`、`GIST/QUANT_COMPARISON_V3.png` 和 `QUANT_COMPARISON_V3_ALL.png`，四方法新测均值±样本SD、高对比色、两位标注，仅PNG，无历史数据拼接。

## 2026-12-29 · SpectraDedup SMQ P10-A

- 实验入口 `baseline/stpq/p10a_projection_reuse/`，归档 `V100/stpq/p10a_projection_reuse/run_20261229_01/`。P9.5 仍为回退，生产路径未改。
- V100 四集 20 个冻结实例逐字段一致，30 个历史点原始 ID 一致。A4 采用校准残差与中心交叉项缓存、编码三段共享输入。DBpedia 的延迟最大宽度投影在受测实例等价，仍慢于残差缓存，直接最大宽和增量拼接有数值差异。
- 六轮配对中，A4 对原生 individual 的完整建库耗时比为 0.673–0.765。固定分区总准备仅三集更快，DBpedia 为 1.076。Cohere 跨集去重在共同质量门槛下冷、热配对加速分别为 1.27×、3.11×。结果仅限归档硬件、形状及工作点。未启动 P10-B。

## 2027-01-02 · SpectraDedup P10-B

- 独立实验 baseline/stpq/p10b_cost_model/，结果 V100/stpq/p10b_cost_model/run_20270102_01/。P10-A A4 保持冻结。72 组合成工作负载复算与 CM-11 完全匹配。四集五种子 CM-5 与 CM-11 切分一致 15/20，5 处分歧全在 Cohere。
- 同一回放池末端打分对照，seed100 直接点各策略 3/6 达标；固定切分事后选点均 6/6，CM-11 对回放池固定索引参考 5/6 达到 90%。GIST 存在召回过滤误拒，Cohere 上 CM-5 选出的点比 CM-11 快 4.56%。未支持 CM-11 普遍优于简单策略，也未满足简化验收。仅 V100 实测，未证实跨架构迁移。无生产修改。
