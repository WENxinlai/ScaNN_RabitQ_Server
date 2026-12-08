# 实验交接：2026-12-08（Asia/Taipei）

> 接手先读本文件、AGENTS.md、PROJECT_MEMORY.md。工作区 `/home/lwx`，分支 `main`，上游 `WENxinlai/ScaNN_RabitQ_Server`。本次只做只读检查和文档交接，**没有停止、重启或提交任何实验任务**。
> 实时进程快照：2026-12-08 15:17–15:25 +08:00。历史 PID/状态文件不能代替实时进程核验。

**最新任务更新：固定分区纯量化比较已完成。** `V100/stpq/pure_quant_comparison/REPORT.md`与LAION/COHERE/GIST各自`QUANT_COMPARISON.png`；15项/45次独立fresh构建、三份精确Top100及最终来源/聚合/显存审计完成。GPU6后台队列4182081和独立诊断队列4187435均已退出，结束核验GPU6为0MiB/0%（使用前重查）。所有分区复用哈希，不改根生产/cuVS核心；PQ为4D/256词、2bits/dim。代码和协议在`baseline/stpq/pure_quant_comparison/`。

STPQ总准备.132938/.257413/.363762秒，完整近邻RMSE3.72825e-5/3.71391e-5/1.10497e-5，显存和其他方法见报告。**native fast在三集均出现少数原生码—因子不一致**，额外非计时全base诊断复现；正式异常重复完整保留，不能将其当作RaBitQ算法固有精度。候选共享归约同步问题仅为源码假设，未改动验证。FINAL_AUDIT通过代表测量来源/完整性，不能理解为fast编码无异常。原始CSV、源hash、诊断与失败恢复证据均保留；数据/GT及诊断原始向量留忽略缓存，不上传。

**最新任务更新：E1–E4归因消融全部完成，最终审计pass。** 结果`V100/stpq/why_faster_than_cuvs/REPORT.md`和同目录8张PNG；14条查询流水线、208点/3744调用、6份nsys/18次捕获查询均完成，分区/源码/原始聚合/launch geometry等校验通过，296次监控无外来GPU进程。GPU6后台队列3995597已退出，结束核验GPU6/4/7空闲（使用前复查）；SSH断联保护证据在setup/DETACHED_PROCESS.json。根生产/cuVS核心和前置固定分区产物未改。

E2相对individual累计阶梯：LAION1→4.686→5.401→5.743、Cohere1→3.189→7.382→8.203、GIST1→2.509→8.392→8.893，分别预算32/96/64、门槛.95/.95/.90，各方法实际Recall不同。QT32对QT16完整QPS为LAION1.021×、Cohere.996×，不能宣称普遍收益。nsys发现native主扫描占94–97% kernel时间；Ours总kernel启动更多（55/55/61对38/38/44），优势不来自总启动次数更少。无ncu，访存量为明确范围的逻辑模型/上下界，不是DRAM计数器。原生时延波动、LAION小batch Recall和fast异常计时组完整保留在报告，不择优删点。

**最新完成更新：固定cuVS分区联合消融12/12全部完成，FINAL_AUDIT.json为pass。** 结果`V100/stpq/fixed_cuvs_partition_ablation/`，入口`REPORT.md`和`QPS_RECALL.png`；协议`baseline/stpq/fixed_cuvs_partition/PROTOCOL.md`。共260聚合点、1560组均值、4680次查询计时及36次正式准备，分区哈希一致、原始聚合与严格Pareto核验通过。GPU6/CPU16–23队列PID1506814已退出；结束后主机核验GPU6/7均0MiB、0%，GPU0–5仍有其他用户任务，使用前须复查。根生产代码及原cuVS源码/库保持本次任务开始时的内容，工作区其他未提交改动保留。下文此前交接快照中的“联合消融未确认”等状态已被此更新取代。

固定门槛（LAION/Cohere≥.95、GIST≥.90）下，Ours相对两种cuVS中较快者为LAION1K/10K 3.890×/4.917×、Cohere1K/10K 6.034×/7.474×、GIST1K 8.892×；相对K-tiled FP16分别1.288×/1.226×/2.374×/2.575×/3.550×。各方法实际Recall不同，无插值。Ours索引显存低于FP16、高于native8-bit；纯编码与不含分区准备的三次均值、标准差均见报告，不能将结论扩展为所有Recall和资源指标的全面优势。原生旋转FP32与原坐标L2边界选簇差异已逐预算审计，固定分区不等于候选集合逐位相同。

**恢复历史（现已完成）：队列PID1506814。** 初始队列PID1497174因过严的“正反序Recall相同”断言停止；未修改原生库也复现轻微输出波动，已恢复既有均值口径并保存范围。LAION individual完整原始查询计时复用，只补两次准备；无查询算法、网格或计时改动。旧源码/状态/失败证据保存在结果目录`attempts/strict_recall_assertion/`。

## 1. 已冻结的方案

- 默认：GPU Spherical K-Means（K=2000、seed100、20轮、frac=1；frac=.5为建库对照）→ STPQ 两阶段表示 → Two-Stage Fused Cluster-Centric Query Kernel。
- 表示：base-only残差PCA，head FP16、tail 8-bit/group32；Stage 1按簇共享候选做WMMA粗扫，局部候选归并为全局Top-R，再融合尾码精排输出Top10。
- 冻结 `(head_dim, R, LOCAL_K)`：LAION `(256,128,32)`、GIST `(160,64,16)`、Cohere `(192,128,32)`、OpenAI-ArXiv `(256,64,32)`。SIFT128D走FP16回退，Ours与同分区FP16共用结果。
- 高维同分布为主；不开展W4路由校准，不追加跨模态T2I。原块内剪枝STPQ Phase0已NO-GO，不实现旧stpq_v1方案。
- **不修改根目录生产文件** `scann_indexing.py / gemini_quantize.py / integration_copy.py`。新增实验在 `baseline/stpq/`、`baseline/partition_opt/`、`baseline/e2e_dedup/`。
- 入口：`baseline/stpq/final_e2e/`；核心 `cuda_v2.py`、`decoupled_stage1_v2.cu`、`fused_merge_rerank.cu`、`full_fp16_tiled.cu`。归并支持tc≤1024，tc2000走等价未融合回退并完整计时。

## 2. 已完成实验与证据

所有相对路径以 `/home/lwx` 为根。以实际 `RESULT.json` 和原始记录为准。

|阶段|已核验状态|关键路径|
|---|---|---|
|阶段1文本离线定参|Cohere/OpenAI各128验证点+8独立test点，均GO|`V100/e2e_final/stage1_new_datasets/REPORT.md`；各数据集 `SELECTION.json / TEST.csv / DATA_MANIFEST.json`|
|2A本地+文本|24+16配置全部complete，每配置3次，共120次正式构建|`V100/e2e_final/stage2_local/partition/`、`stage2_text/partition/`|
|2B本地|26条独立方法/数据集链路complete，另1条SIFT FP16 alias；此前4项STPQ失败均补齐|`V100/e2e_final/stage2_local/query/`、`REPORT.md`|
|2B文本|17条链路complete，OpenAI原系统1条unsupported_dimension；外部baseline均完成|`V100/e2e_final/stage2_text/query/`、`REPORT.md`、`QUEUE_STATUS.json`|
|五数据集汇总|已生成|`V100/e2e_final/five_dataset_summary/REPORT.md`、`TARGET_QPS.csv`、`ALL_QUERY_POINTS.csv`、`SOURCES.json`|
|统一样式展示|已生成，旧图保留|`V100/e2e_final/presentation/`；样式 `baseline/stpq/plot_style.py`|
|分区显存诊断|三数据集×五方法×3次=45次，完成|`V100/e2e_final/partition_memory_diagnostic/REPORT.md`、`VALIDATION.json`|
|阶段3 W3|49项complete、2项failed；1396配置/13960次正式计时；尚无文本去重|`V100/e2e_dedup/REPORT.md`、`QUEUE_STATUS.json`、`runs/*/RAW.csv`、`runs/*/*_DECISIONS.csv.gz`、`presentation/`|

2B目标Recall门槛下最快实测QPS（各方法实际Recall不同，无插值）：

|数据集/batch|Ours|同分区FP16|CAGRA|
|---|---:|---:|---:|
|SIFT/1K|974329|同一结果|509484|
|SIFT/10K|2113350|同一结果|824089|
|LAION/1K|360963|267214|230233|
|LAION/10K|772666|547201|273441|
|GIST/1K|395381|101463|28011|
|Cohere/1K|302859|124210|150046|
|Cohere/10K|513098|176768|174193|
|OpenAI/1K|278486|83622|100556|
|OpenAI/10K|477252|114661|105741|

目标为GIST≥.90，其余≥.95；GIST CAGRA实测.95655、Ours .90560，不能声称严格等Recall速度比。

W3修正版SemHash已跳过记录完全匹配，保留原生1000候选扩展与精确核验；旧含完全匹配结果位于 `attempts/with_record_exact_20261207/`，不得混入。NeMo采用 `CachedNeMoRunner`：每K对历史库聚类一次，重复查询复用分区，官方簇内pairwise仍包含S–S运算。W3计时为主存query→主存去重标记，含传输和FP64余弦核验，不能直接与2B GPU常驻QPS混比。重复GT是精确余弦阈值标记，不是人工语义标注。

## 3. 后台状态、资源与数据位置

### 当前任务状态

**本项目没有仍在运行的GPU/CPU实验进程。** 主机 `/proc`、`ps` 和 `nvidia-smi` 已核验；GPU6/7均0MiB、0%。不要因旧状态中的PID或failure字段而重启整队列。

|历史任务|原GPU / CPU|历史PID（均已不存在）|入口与日志|剩余内容|
|---|---|---|---|---|
|阶段1队列|最后GPU7|2885211|`baseline/stpq/run_final_stage1.py`；`V100/e2e_final/stage1_new_datasets/QUEUE.log`、各集`RUN.log`|已完成，无等待时间|
|阶段2本地原队列|GPU6 / CPU0–7|2842598|`python -m baseline.stpq.final_e2e.queue --gpu 6`；`stage2_local/logs/`|旧4个失败已恢复|
|阶段2恢复调度/文本子队列|GPU6 / CPU0–7|286355 / 288268|`python -m baseline.stpq.final_e2e.recovery_queue --gpu 6`；`V100/e2e_final/recovery_text_20261207/QUEUE.log`、`stage2_text.log`；`stage2_text/logs/`|测量已完成；汇总状态清理/归档|
|W3修正版队列|GPU7 / CPU8–15；SemHash CPU|1646915|`baseline/e2e_dedup/queue.py`；`V100/e2e_dedup/logs/`|两项GIST NeMo失败待修复；无法给出可靠ETA|
|分区显存诊断|GPU6 / CPU16–23|当前无存活PID|`python -m baseline.stpq.final_e2e.partition_memory --gpu 6`；`V100/e2e_final/partition_memory_diagnostic/`|15配置全部完成|

- `stage2_local/QUEUE_STATUS.json`保留最初四项失败；后来结果均complete。恢复控制`STATUS.json`保留OPENAI CAGRA低预算smoke失败，但高预算复核和正式CAGRA已经完成。参见 `stage2_text/setup/attempts/cagra_low_budget_gate/RESOLUTION.json`；不要覆盖历史失败证据。
- W3失败日志：`V100/e2e_dedup/logs/GIST_nemo_k64_1796644986818495408.log`（恢复cuML路由与1条历史标签不一致）；`GIST_nemo_k1_1796677598769364116.log`（官方Parquet写出出现cudaErrorIllegalAddress；异常包装为MemoryError，尚不能断言纯OOM）。
- 最新GPU快照：0/1/2/3/5/6/7空闲；GPU4约7930MiB、100%，为其他用户zyl任务，**禁止干扰**。PID1351714，父PID1349264；命令为 `/home/zyl/data/graphweft-adaptive-v1/analysis/known_graph_gpu_20261207_220010/ip_sssp_m256_bank8_20261208/probe --graph=.../datasets/tech-ip --algorithm=1 --M=256 ... --repetitions=2`，父进程`python -u .../campaign.py`。输出参数指向该目录`round-01/1796710898153904688`；无权限读取stdout链接，不推测日志/剩余时间。其他用户CPU服务未触碰。
- 本用户仅发现Codex代理服务PID1015847及本次短暂检查进程；无训练/下载/Ray实验worker。以后启动前须重新检查；本次未启动任何任务。

### 空间快照

|资源|余量|
|---|---:|
|`/home`（3.7T盘）|约4.6GiB，显示100%|
|`/`及`/tmp`（同盘）|约3.0GiB，显示100%|
|主机`/dev/shm`（126GiB）|约112GiB可用，已用15GiB|
|主机RAM|251GiB总量，约220GiB available|
|Swap|63GiB总量，约56GiB空闲|

禁止本轮清理或移动下载文件。沙箱进程/GPU及`/dev/shm`视图可能不同；真实状态使用获批只读主机命令核验。

### 数据/缓存（勿上传、勿删除）

- **Cohere**：`/home/lwx/.cache/e2e_final/stage1/COHERE/`；**OpenAI-ArXiv**：同目录`OPENAI/`。两目录均已存在 `source_prefix.fbin`、`base.npy`、`validation.npy`、`test.npy`、`source_ids.npz`、`SPLIT.json`、`test_gt.npz`、`validation_gt.npz`、`partition.npz`、`pca.npz`。base分别约3.072GB/6.144GB，位于/home实体文件，非/dev/shm。
- 两文本各从公开源前1,030,000条随机划分1M base+10K validation+10K test，按源ID及归一化字节排除跨集重复。来源URL/哈希见各集`DATA_MANIFEST.json`；不是全语料随机样本。`stage2_text/input/{COHERE,OPENAI}`位于`.cache/e2e_final/`，base/query为指向阶段一文件的链接。
- **LAION**原始 `/home/lwx/LAION/img_emb_0.npy`：前990448为base，末10000为image query；别用旧1M+448口径。标准输入 `/home/lwx/.cache/e2e_final/stage2_local/input/LAION/`，含`base.npy/query.npy/gt.npy/MANIFEST.json`；旧共同缓存 `.cache/stpq/cuda_v2/LAION_partition.npz`、`LAION_gt.npy`。
- **SIFT/GIST**阶段二及W3标准输入同上`input/SIFT/`、`input/GIST/`。GIST源归一化缓存 `.cache/stpq/decoupled_v2/GIST_base.npy`、`GIST_query.npy`、`GIST_ID_gt.npy`；10条零向量保留、cosine规定0，原生库路径的零ID处理需保持一致。
- 各方法新分区/布局缓存：`.cache/e2e_final/stage2_local/`、`stage2_text/`；W3 `.cache/e2e_dedup/`。
- NeMo临时Parquet/Ray原路径：主机`/dev/shm/lwx_w3_<job>_<pid>/`、`/dev/shm/w3r<pid>/`，不承载上述文本base；检查仍有`lwx_w3_ray_351162`、`lwx_w3_ray_352798`及相应smoke目录，均保留。不要无差别删除/dev/shm。

### 汇总入口（只重建报告，不提交实验）

从 `/home/lwx` 使用 `/home/lwx/.conda/envs/TCR/bin/python`：

```bash
FINAL_E2E_SCOPE=stage2_local /home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.final_e2e.report
FINAL_E2E_SCOPE=stage2_text /home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.final_e2e.report
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.final_e2e.aggregate
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.plot_final_results
/home/lwx/.conda/envs/TCR/bin/python -m baseline.e2e_dedup.report
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.final_e2e.partition_memory --summarize
```

历史图先留档；图表生成器应先核验符合最新严格Pareto要求。本次交接未执行这些重绘命令。

## 4. 待办优先级（当前无任务自动接续）

1. **阶段二收尾归档**：文本外部baseline已完成，无需重复测。复核/归档43条complete链路及alias/unsupported，补最新完成状态说明；原系统1536D受自身kernel共享内存限制，cuVS RaBitQ不受此限制。结果目录仍有未提交文件，新会话须审计后单独提交，不能认为本次文档提交已上传全部实验数据。
2. **W3剩余与文本去重**：定位并修复GIST NeMo K64/K1两失败，仅补必要项；严格保留SemHash skip-record-exact及NeMo缓存复用口径。Cohere/OpenAI W3尚未实现/启动，先诊断阈值正例、提出具体网格确认。
3. **统一图表**：公共样式和presentation已完成一版；检查所有主曲线均从未修改原始点使用严格Pareto筛选，规范标签、固定高对比颜色、PNG。保留旧图和数据来源；不自动把历史图当当前分区结果。
4. **纯量化/下游准备3次独立计时**：当前完整建库和分项不能直接替代固定分区后独立重建3次的严格消融。需包含PCA/旋转/量化/布局/静态准备，FP16记录转换/重排；区分量化本身与查询就绪总准备。
5. **STPQ 4-bit尾码显存探索**：待办，当前接纳版为8-bit。旧4-bit掉点结果只作背景；先离线质量检查，未授权新CUDA实现/性能网格。
6. **固定cuVS原生分区的联合消融（最新待启动请求）**：LAION/Cohere/GIST，同一cuVS K2000中心和标签，比较STPQv2、K-tiled FP16、cuVS RaBitQ individual/fast。本会话仅只读审计，**尚未导出分区、实现新适配器、确认网格或正式测量**；输出目标 `V100/stpq/fixed_cuvs_partition_ablation/`。

该最新请求的接续线索：

- `baseline/stpq/final_e2e/rabitq_bridge.cu`已调用原生build/search并补齐原生load_transposed等价short-code转置；每次build仍会重新聚类。
- `baseline/rabitq_encoder_transfer/bridge.cu`已有传入固定centers/labels的 `IVFGPU::construct_on_gpu`，但只导出编码后销毁索引；新实验需要保留原生索引并用其原生查询kernel。
- `cuvs_rabitq/cpp/src/neighbors/ivf_rabitq/gpu_index/ivf_gpu.cuh`提供原始IDs、cluster_meta getters，可探索重建labels；centers是否可原样导出仍待查。其`rotated_centroids_`为私有成员，不应未经验证反旋转当原始中心。
- `cpp/include/cuvs/neighbors/ivf_rabitq.hpp`中带centroids/cluster_ids的接口是历史新增`quantize_only`计时接口，**不是已核验可返回可查询索引的公共build重载**。默认n_lists1024/bits3/kmeans20/max_train256/fast=true；新请求K2000，8-bit与LUT16需写入待确认协议，不能称所有参数都用默认。
- 固定分区同时需审计native L2选簇与自有IP选簇差异、GIST零向量、标签原始ID映射；重新做base-only PCA，维度/R/local沿用冻结配置。若需只读访问器改动cuVS，按用户要求先确认。不得擅改第三方现有修改。

## 5. 环境、合规与Git

- TCR：`/home/lwx/.conda/envs/TCR`（PyTorch2.6.0+cu124；Faiss GPU distribution1.14.1.post1）。cuVS公共基线：`cuvs_env` 26.2.0。RaBitQ编译：`cuvs_bench_env`，本地修改源码VERSION26.06.00，桥接构建指纹见`stage2_local/setup/RABITQ_BUILD.json`；不能称原封不动发行版。NeMo `.venvs/nemo_curator`及已审计overlay；SemHash `.venvs/semhash_sift_20261111`，调用用`baseline/e2e_dedup/run.sh`保持环境。
- **严禁使用 `V100/polished/` 手改数据。** 严格Pareto：存在真实点j满足recall_j≥recall_i且qps_j≥qps_i、至少一项严格大于，则去掉i；所有方法同函数，直线连接，不平滑、不插值伪造数据。
- 新性能网格先确认；单卡独立进程串行计时，禁止与其他任务共享计时GPU。检查后空闲不等于永久预留；不可停止别人进程。
- 2B从GPU FP32query到GPUtop10，2warm+3×3正反序均值；W3从主存query到主存flags，2warm+5次正反序合并中位/IQR。准备成本、常驻、活跃峰值、NVML采样峰值分别报告。
- 当前工作树存在其他研究未提交修改：检查时19个tracked修改、706个untracked条目；包括根生产代码、kernel和W3结果。**本次只提交HANDOFF_STATE.md与PROJECT_MEMORY.md，不隐式提交其他工作。** 原根文件修改来自此前任务，保留不动。
- 本次之前HEAD `642f82f`。后续 `git log -1` 获取本次交接提交。不要强推、重写历史、丢弃未提交变更；数据集、`.pt`、完整第三方源码不上传。另一个论文worktree/分支不切换。
