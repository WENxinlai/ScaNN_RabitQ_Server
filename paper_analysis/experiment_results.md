# 实验结果与完成状态

更新日期：2026-11-28。项目目录：`/home/lwx`。本次工作为已有实验归档与核验，没有启动新的性能测量。

本文提供可用于论文/周报的结果、计时边界、原始数据路径和后续缺口。截图用于定位结果，数值优先从保存的 JSON/CSV/报告提取。版本与提交对应关系见 [version_evolution.md](version_evolution.md)。

## 1. 阅读规则与当前结论

- **已完成**：指定数据集、参数网格已有正式结果和检查；不代表所有数据集、任意参数或整个研究问题已完成。
- **部分完成**：有实测，但缺其他场景、质量目标或因果消融。
- **未完成/待确认**：尚无本轮所需证据；计划文字、后台启动记录、预览图均不替代完成记录。
- QPS 门槛表选取满足目标 Recall 的最快有效实测点，并列出实际 Recall；不插值，不把实际召回不同的两个点称为严格等 Recall 对照。
- 多轮汇总保留测量来源；不把历史 baseline 与新版本的比较写为同场同卡重测。

**当前可支持的结论：** 最新已接纳查询实现较同索引 Original 明显加速；在所测 GPU 常驻 ANNS 场景的多个 Recall 门槛上超过 CAGRA，SIFT 小 batch 等场景仍有差距。8-bit 表示降低查询所需存储，但 SIFT/T2I 的量化消融显示 FP16 无量化查询更快。cuVS 原生量化准备也快于我们的融合量化。SIFT 完整 self-join 中，Tagore/cuVS 的直接构图路径在部分代表质量门槛上更快。论文应同时保留这些适用边界。

## 2. 数据、环境与指标

### 2.1 数据集

| 任务/数据集 | 历史库或 base | 实际评测 query | 原始维度 | 量化/部分扫描补齐维度 | 数据关系 |
|---|---:|---:|---:|---:|---|
| ANNS：SIFT | 1,000,000 | 前1,000 / 10,000 | 128 | 128 | 独立 query |
| ANNS：Yandex T2I | 1,000,000 | 独立文件前1,000 / 10,000 | 200 | 256 | 跨模态/OOD |
| ANNS：LAION | 1,000,000 | 独立文件前1,000 / 10,000 | 512 | 512 | text→image |
| 最新阈值去重：SIFT | 1,000,000 | 原 query 前100 / 1,000 / 10,000 | 128 | 128 | 固定 S，Q 不插入 S |
| 最新阈值去重：LAION | **900,000** | 图片 Q 前100 / 1,000 / 10,000 | 512 | 512 | image→image，与 S 互斥 |
| self-join：SIFT | 100K接入，正式1M | 全部 base 都作 query | 128 | 128 | 原始 FP32、L2，排除自身ID |

T2I 完整 query 文件有100K条，主性能图使用前10K。LAION 图片去重从既有图片集合按 seed100 划分 S900K、校准C10K、正式Q10K及保留部分；该任务不能标为1M历史库。SIFT主要作为系统与阈值检索补充，不等同真实文本/图像语义判重。

数据目录：`SIFT/`、`Text2Image/`、`LAION/`。原始缓存映射：`kmeans_cache_sift.pt`→SIFT，`kmeans_cache.pt`→T2I。不同日期的 P0/fresh-build/cache 应以各运行 DATA/LOCK/SHA 为准，不能只按同名数据集混用。

数据来源核对：[PROJECT_MEMORY.md](/home/lwx/PROJECT_MEMORY.md) 第3、5、17节；[V100/index_build_comparison/20261118_formal_v1/DATA.json](/home/lwx/V100/index_build_comparison/20261118_formal_v1/DATA.json)；[V100/semantic_dedup_incremental/20261112_laion_image_calibration_v1/DATA.json](/home/lwx/V100/semantic_dedup_incremental/20261112_laion_image_calibration_v1/DATA.json)。

### 2.2 运行环境

服务器有8张 V100-SXM2-32GB；主实验单卡。大部分队列同卡串行；self-join三方法按用户要求分卡同时执行，另行披露共享CPU/主存影响。

| 实现 | 已使用环境 | 已核对版本/说明 |
|---|---|---|
| Ours | `/home/lwx/.conda/envs/TCR` | PyTorch 2.6.0+cu124，自定义CUDA/sm70；以每轮记录为准 |
| cuVS IVF-Flat/PQ、ScaNN CPU | `/home/lwx/.conda/envs/cuvs_env` | cuVS 26.2.0、ScaNN 1.4.2；ScaNN为CPU独立实现 |
| 本地 cuVS IVF-RaBitQ | `/home/lwx/.conda/envs/cuvs_bench_env` | 链接本地静态库/二进制；不能用pip元数据代替源码SHA |
| NeMo | `/home/lwx/.venvs/nemo_curator` | NeMo Curator1.3.0、cuML25.10、Python3.11 |
| SemHash | `/home/lwx/.venvs/semhash_sift_20261111` | SemHash0.5.0、Vicinity0.4.6、USearch2.26.6；CPU |
| SemDeDup | `/home/lwx/.venvs/semdedup_sift_20261111` | 原论文代码的固定S适配；局部Faiss GPU环境 |

构建比较CPU方法限制8逻辑核；Hitcher实验限制24核。baseline的适配补丁、实际GPU UUID及依赖以各原始运行记录为准。

环境审计：[V100/index_build_comparison/20261118_setup/ENVIRONMENT_AUDIT.json](/home/lwx/V100/index_build_comparison/20261118_setup/ENVIRONMENT_AUDIT.json)；正式参数：[V100/index_build_comparison/20261118_setup/PROTOCOL.md](/home/lwx/V100/index_build_comparison/20261118_setup/PROTOCOL.md)。环境审计中的早期“待确认”状态由后续正式54/54结果覆盖。

### 2.3 四种计时/质量口径

| 实验 | 起止与包含项 | 排除项 | 质量/统计 |
|---|---|---|---|
| GPU常驻ANNS | GPU FP32 query→预处理/选簇/任务准备/扫描/局部与全局top10→GPU输出 | IO、共同归一化、初始传输/回传、GT、JIT、建索引 | cosine精确GT，Recall@10；2预热+3×3平均 |
| Hitcher对比 | 主存query提交→完整主存top10，计传输/CPU-GPU调度/选择/合并 | IO、共同归一化、GT、JIT、构建 | cosine；等nlist轮2预热+3次中位数 |
| SIFT self-join | 主存S→fresh构建/全部N查询或直接构图/去自身去重/原始L2重排→主存N×10 | IO、GT、JIT、审计/压缩 | 全量输出；seed100抽10K行对全1M精确GT；每配置3次 |
| 最新跨集合阈值去重 | 主存Q→候选/精确验证/阈值判断→主存flags；固定S准备单列 | embedding、输入IO、GT、首次索引准备 | 查询级重复Recall/Precision；2预热+5次中位数/IQR |

历史查询优化主图沿用“预处理均值＋pipeline均值”的分段计时；后续消融多用连续完整查询墙钟。二者均排除初始传输，但数值不能不加说明地互换。正式计时与event/CUPTI插桩诊断分开。

## 3. 索引构建时间：三组对照（已完成）

单位秒。下列方法名按展示要求不附“历史”字样；来源日期在表外说明。Ours/CAGRA/GGNN/Jasper复用归档三次均值，其他六方法为2026-11-18队列54/54次fresh build。**这些表控制的是已确认配置，不保证相同训练工作量或相同查询Recall。**

### 3.1 与图索引ANNS方法比较

| 方法 | SIFT 1M | T2I 1M | LAION 1M |
|---|---:|---:|---:|
| Ours | 9.554 | 10.663 | 24.180 |
| CAGRA | 25.462 | 26.302 | 24.936 |
| GGNN | 13.913 | 39.402 | 98.838 |
| Jasper | 2.523 | 7.494 | 21.194 |

Ours低于这批CAGRA/GGNN构建均值，LAION较CAGRA仅少0.756秒（约3%）；Jasper三数据集均更快。未同场重测，尤其小差距不作稳定胜出的保证。

### 3.2 与IVF类及ScaNN CPU比较

| 方法 | SIFT 1M | T2I 1M | LAION 1M |
|---|---:|---:|---:|
| Ours | 9.554 | 10.663 | 24.180 |
| cuVS IVF-Flat | 14.446 ± 0.141 | 16.095 ± 0.075 | 20.746 ± 0.197 |
| cuVS IVF-PQ | 1.934 ± 0.089 | 5.626 ± 0.097 | 6.511 ± 0.231 |
| cuVS IVF-RaBitQ | 0.536 ± 0.015 | 0.741 ± 0.004 | 1.102 ± 0.017 |
| ScaNN CPU | 32.642 ± 0.286 | 50.365 ± 0.130 | 162.443 ± 28.992 |

±为样本标准差。IVF-Flat全量训练/最多300轮；IVF-PQ 50%训练/20轮，pq_bits=8、pq_dim128/256/512；IVF-RaBitQ每簇最多256训练样本/20轮、每维8-bit。均2000簇。ScaNN为2000叶子、1M训练、score_ah(2,0.2)、reorder500。Ours采用各向异性目标、seed100、T=.1、最多100轮、tol1e-5。

cuVS IVF-RaBitQ在此固定配置下构建最快；不能据本表推导同Recall下的总体优势。Ours的9–24秒也不能直接称为纯ScaNN分区时间，其中包含量化和重排。

### 3.3 语义去重方法的索引/分区准备

| 方法及测量范围 | SIFT 1M | T2I 1M | LAION 1M |
|---|---:|---:|---:|
| Ours：索引构建 | 9.554 | 10.663 | 24.180 |
| SemHash CPU：原生索引构建 | 79.074 ± 0.771 | 103.738 ± 13.298 | 174.178 ± 16.422 |
| NeMo：官方聚类工作流 | 38.182 ± 0.657 | 48.923 ± 1.327 | 88.458 ± 5.891 |
| NeMo：CPU输入到分区/路由器就绪 | 49.288 ± 1.283 | 63.660 ± 3.265 | 107.526 ± 5.815 |

SemHash为M16/expansion_add128；NeMo为K2000/最多300轮。NeMo含官方工作流必要IO/actor管理，总准备另含序列化及静态布局，未运行pairwise去重；外部Ray启动另列cold成本。这里的M16/K2000与后面查询曲线采用M4/各K不一一配对，不能直接相加生成“同配置总成本”。

### 3.4 原始数据与完整边界

原生构建排除数据文件读取、共同归一化、初始H2D、导入/JIT、输出审计；GPU方法输入已在GPU，CPU方法输入在主存。需要CPU输入→可查询索引的数值请使用 `host_to_ready_s`，不能与原生API耗时混列。Ours 09-22均值未包含10月才新增的静态查询context。

- [54次构建总表/均值标准差中位数](/home/lwx/V100/index_build_comparison/20261118_formal_v1/SUMMARY.csv)

- [逐次JSON](/home/lwx/V100/index_build_comparison/20261118_formal_v1/jobs)

- [构建比较报告](/home/lwx/V100/index_build_comparison/20261118_formal_v1/COMPARISON.md)

- [最终审计](/home/lwx/V100/index_build_comparison/20261118_formal_v1/FINAL_AUDIT.json)

- [Jasper构建原值及分项](/home/lwx/V100/similarity_join_analysis/20261030_jasper/REPORT.md)

- [旧图方法总报告](/home/lwx/V100/anns_bang/REPORT.md)

Ours 09-22分项复算（秒；完整计时与分项之和有少量调度差异）：

| 数据集 | 完整构建三次 | 分区均值 | 量化均值 | 重排均值 | 数据 |
| --- | --- | --- | --- | --- | --- |
| SIFT | 9.564272 / 9.545191 / 9.552970 | 9.145316 | 0.406541 | 0.002005 | [原始JSON](/home/lwx/V100/index_build_optimization/20260922/SIFT.json) |
| T2I | 10.651627 / 10.621817 / 10.714300 | 10.215762 | 0.443207 | 0.003324 | [原始JSON](/home/lwx/V100/index_build_optimization/20260922/T2I.json) |
| LAION | 23.742685 / 24.505882 / 24.292819 | 23.600870 | 0.573319 | 0.005964 | [原始JSON](/home/lwx/V100/index_build_optimization/20260922/LAION.json) |

## 4. GPU常驻 ANNS 查询性能

### 4.1 图方法六线主图（已完成指定网格）

图中包含 Ours、CAGRA、GGNN、GANNS、BANG、Jasper。最新Ours采用查询第13轮接纳版本，SIFT小batch沿用第12轮；各baseline来自独立归档轮次。

- [V100/similarity_join_analysis/20261030_jasper/QPS_RECALL_6METHODS_JASPER.png](/home/lwx/V100/similarity_join_analysis/20261030_jasper/QPS_RECALL_6METHODS_JASPER.png)

- [V100/similarity_join_analysis/20261030_jasper/ALL_POINTS.csv](/home/lwx/V100/similarity_join_analysis/20261030_jasper/ALL_POINTS.csv)

- [V100/similarity_join_analysis/20261030_jasper/RECALL_TARGETS.csv](/home/lwx/V100/similarity_join_analysis/20261030_jasper/RECALL_TARGETS.csv)

- [V100/similarity_join_analysis/20261030_jasper/SOURCES.json](/home/lwx/V100/similarity_join_analysis/20261030_jasper/SOURCES.json)

- [V100/query_optimization/20261011_routing_transfer/QPS_RECALL_BEFORE_AFTER.png](/home/lwx/V100/query_optimization/20261011_routing_transfer/QPS_RECALL_BEFORE_AFTER.png)

**Recall@10≥0.95：QPS（实际Recall）**，k表示千次查询/秒。

| 数据集 | batch | Ours | CAGRA | GGNN | GANNS | BANG | Jasper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIFT | 1000 | 795.0k (0.95770) | 895.0k (0.96360) | 214.1k (0.95950) | 168.5k (0.95520) | 126.5k (0.96440) | 213.4k (0.96460) |
| SIFT | 10000 | 2020.2k (0.95076) | 1217.1k (0.95702) | 599.4k (0.95354) | 347.4k (0.96158) | 162.6k (0.97089) | 343.8k (0.96398) |
| T2I | 1000 | 333.5k (0.95390) | 217.6k (0.95060) | 39.1k (0.95310) | 11.3k (0.95660) | 43.9k (0.95440) | 68.6k (0.96270) |
| T2I | 10000 | 729.4k (0.95030) | 134.8k (0.95803) | 50.8k (0.95644) | 15.7k (0.95720) | 56.4k (0.95340) | 95.8k (0.96022) |
| LAION | 1000 | 126.9k (0.95210) | 92.9k (0.95220) | 20.7k (0.95350) | 未达 | 17.9k (0.95620) | 11.6k (0.95660) |
| LAION | 10000 | 148.5k (0.95010) | 107.5k (0.95012) | 29.2k (0.95312) | 未达 | 19.8k (0.95762) | 14.5k (0.95426) |

**Recall@10≥0.98：QPS（实际Recall）**，k表示千次查询/秒。

| 数据集 | batch | Ours | CAGRA | GGNN | GANNS | BANG | Jasper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIFT | 1000 | 588.6k (0.98060) | 574.8k (0.98730) | 83.8k (0.98680) | 84.8k (0.98120) | 81.3k (0.99180) | 73.9k (0.98240) |
| SIFT | 10000 | 889.0k (0.98160) | 795.1k (0.98066) | 300.7k (0.98860) | 142.2k (0.98455) | 135.5k (0.98312) | 113.5k (0.98220) |
| T2I | 1000 | 181.9k (0.98040) | 58.0k (0.98990) | 9.4k (0.98690) | 未达 | 17.2k (0.98340) | 37.5k (0.98370) |
| T2I | 10000 | 260.3k (0.98054) | 84.4k (0.98144) | 10.4k (0.98984) | 未达 | 23.8k (0.98268) | 48.2k (0.98176) |
| LAION | 1000 | 49.4k (0.98120) | 28.0k (0.98500) | 5.7k (0.98540) | 未达 | 7.1k (0.98240) | 未达 |
| LAION | 10000 | 51.9k (0.98029) | 31.3k (0.98493) | 7.4k (0.98530) | 未达 | 8.9k (0.98072) | 未达 |

解释：Ours在95%门槛的SIFT大batch、T2I两batch及LAION两batch优于归档CAGRA点；SIFT小batch仍低于CAGRA。Jasper本轮84个查询点及9次构建完成，LAION最高Recall仅.97480/.97457，.98/.99尚未覆盖。GANNS扩展参数后仍有覆盖/速度限制，不能按早期曲线趋势外推。BANG LAION采用PQ256，T2I/SIFT采用各自已验证的单索引完整容量扫描；每条曲线不混合不同索引的点。

### 4.2 IVF类旧图（已完成历史测量，最新版同口径主图待补）

用户提供的IVF截图对应早期结果，Ours尚未经历10月查询优化。原始目录如下；不能把旧曲线标为最新版Ours。旧IVF-RaBitQ还需核对原始L2/归一化cosine协议，不能只根据方法名合并到现六方法主图。

- [V100/QPS_recall_SIFT_recall10_batch1000_log](/home/lwx/V100/QPS_recall_SIFT_recall10_batch1000_log)

- [V100/QPS_recall_SIFT_recall10_batch10000_log](/home/lwx/V100/QPS_recall_SIFT_recall10_batch10000_log)

- [V100/QPS_recall_T2I_recall10_batch1000_log](/home/lwx/V100/QPS_recall_T2I_recall10_batch1000_log)

- [V100/QPS_recall_T2I_recall10_batch10000_log](/home/lwx/V100/QPS_recall_T2I_recall10_batch10000_log)

旧日志按其保存的Recall字段取≥.95最快点（QPS及实际Recall；仅归档，不替代新协议）：

| 数据集 | batch | 旧Ours | cuVS IVF-Flat | cuVS IVF-PQ | ScaNN CPU parallel |
|---|---:|---:|---:|---:|---:|
| SIFT | 1000 | 250,326（0.95590） | 53,871（0.95600） | 未达 | 44,145（0.95160） |
| SIFT | 10000 | 453,683（0.95890） | 59,463（0.95660） | 未达 | 76,541（0.95557） |
| T2I | 1000 | 136,368（0.95350） | 35,014（0.95320） | 5,339（0.95210） | 20,182（0.95280） |
| T2I | 10000 | 235,942（0.95172） | 38,747（0.95000） | 6,992（0.95031） | 37,359（0.95495） |

旧Ours四组主日志均未达到.99；IVF-PQ最高Recall约SIFT .9204/.91392、T2I .9614/.96373。SIFT截图中的cuVS RaBitQ曲线需进一步确认独立结果来源与度量，本文不从图片读出精确数值。

旧门槛数值与计时字段说明见 [PROJECT_MEMORY §5–6](/home/lwx/PROJECT_MEMORY.md)；cuVS IVF-RaBitQ源头在 `cuvs_rabitq/`，本轮量化对照使用其源码不代表重测了原生LUT16查询。

## 5. Hitcher 跨集合 kNN-join（已完成）

采用论文Zenodo归档，保留官方cluster-centric与hitch-ride调度，补齐公开代码中的局部top-k/完整输出合并，并计入所有费用。两方法nlist=2000，中心/训练方式不同；Hitcher FP32、100K训练样本、20轮、seed100。Ours历史top_c全网格；Hitcher nprobe=1/2/4/8/16/32/64/128/256/512/1024/1536/2000。

**主存到主存计时**，2预热+3次中位数，单GPU0串行。与GPU常驻六方法图独立。

| 数据集 | batch | Ours QPS / Recall（≥.95） | Hitcher QPS / Recall（≥.95） |
|---|---:|---:|---:|
| SIFT | 1000 | 619.9k / .9577 | 14.9k / .9515 |
| SIFT | 10000 | 1451.9k / .9508 | 15.9k / .9557 |
| T2I | 1000 | 304.2k / .9539 | 5.6k / .9566 |
| T2I | 10000 | 674.3k / .9503 | 5.0k / .9598 |
| LAION | 1000 | 103.3k / .9521 | 0.6k / .9912 |
| LAION | 10000 | 143.6k / .9501 | 0.6k / .9913 |

三次构建/准备中位秒（Ours/Hitcher）：SIFT9.88/45.11，T2I10.97/42.82，LAION24.56/53.67。Ours计入H2D与静态context；Hitcher含索引文件写出，不能替换第3节原生构建均值。

LAION Hitcher .918→.991之间预算稀疏，门槛点实际Recall差距较大。整体差异包括调度等待、CPU工作、传输、输出补齐，尚无完整因果profiling把差距归于单一kernel。LAION nprobe1两个无效输出点保留并排除绘图；其他点通过有效ID/距离核验。

- [V100/similarity_join_analysis/20261030_equal_nlist_2000/REPORT.md](/home/lwx/V100/similarity_join_analysis/20261030_equal_nlist_2000/REPORT.md)

- [V100/similarity_join_analysis/20261030_equal_nlist_2000/ALL_POINTS.csv](/home/lwx/V100/similarity_join_analysis/20261030_equal_nlist_2000/ALL_POINTS.csv)

- [V100/similarity_join_analysis/20261030_equal_nlist_2000/QPS_RECALL_OURS_HITCHER_EQUAL_NLIST.png](/home/lwx/V100/similarity_join_analysis/20261030_equal_nlist_2000/QPS_RECALL_OURS_HITCHER_EQUAL_NLIST.png)

- [baseline/hitcher_adapter/EQUAL_NLIST_PROTOCOL.md](/home/lwx/baseline/hitcher_adapter/EQUAL_NLIST_PROTOCOL.md)

## 6. SIFT kNN self-join（已完成SIFT正式网格）

共同输出全部1M×10主存邻居，排除自身/无效/重复ID，以原始L2候选重排。Ours每配置重新构建并查询全部1M；cuVS NN-Descent/Tagore直接构图后整理输出。Tagore使用V100适配的GNN-Descent阶段，不取导航剪枝图当作kNN结果。

Ours：2个内部batch×10档top_c×3次=60任务；cuVS/Tagore各2/4/8/12/20轮×3次=15任务。Ours GPU0，cuVS GPU4，Tagore GPU5，均V100；共享主机且CPU亲和性不同，不作同卡串行的小差距显著性结论。

| 目标Recall | Ours batch1000：秒 / 实际Recall | Ours batch10000：秒 / 实际Recall | cuVS NN-Descent：秒 / 实际Recall | Tagore：秒 / 实际Recall |
|---|---|---|---|---|
| ≥.90 | 11.742 / .90881 | 10.720 / .90881 | 9.594 / .99660 | 5.562 / .96354 |
| ≥.95 | 11.971 / .96436 | 11.024 / .96436 | 9.594 / .99660 | 5.562 / .96354 |
| ≥.98 | 12.203 / .98967 | 11.247 / .98967 | 9.594 / .99660 | 6.899 / .99299 |
| ≥.99 | 12.832 / .99769 | 11.866 / .99769 | 9.594 / .99660 | 6.899 / .99299 |
| ≥.999 | 14.269 / .99940 | 13.141 / .99940 | 12.134 / .99905 | 未达 |

表为三次中位完整任务时间，要求每次Recall都达到门槛。Ours原始L2适配保留原向量进行候选精排，与cosine纯量化路径不同。此处没有观察到Ours优于两种直接构图方法的完整任务优势。

- [V100/similarity_join_analysis/20261031_self_join_comparison/REPORT.md](/home/lwx/V100/similarity_join_analysis/20261031_self_join_comparison/REPORT.md)

- [V100/similarity_join_analysis/20261031_self_join_comparison/SUMMARY.csv](/home/lwx/V100/similarity_join_analysis/20261031_self_join_comparison/SUMMARY.csv)

- [V100/similarity_join_analysis/20261031_self_join_comparison/ALL_RUNS.csv](/home/lwx/V100/similarity_join_analysis/20261031_self_join_comparison/ALL_RUNS.csv)

- [V100/similarity_join_analysis/20261031_self_join_comparison/SELF_JOIN_TIME_RECALL_HIGH_RECALL.png](/home/lwx/V100/similarity_join_analysis/20261031_self_join_comparison/SELF_JOIN_TIME_RECALL_HIGH_RECALL.png)

- [V100/similarity_join_analysis/20261031_self_join_l2_formal](/home/lwx/V100/similarity_join_analysis/20261031_self_join_l2_formal)

- [V100/similarity_join_analysis/20261031_self_join_baselines_parallel](/home/lwx/V100/similarity_join_analysis/20261031_self_join_baselines_parallel)

完整邻居数组的位置以逐次RESULT.json为准，旧报告记录部分存于`/tmp`；持久化及当前可用性尚需单独审计。T2I/LAION self-join、更大k、同卡重测尚未完成。

## 7. 语义去重：固定历史库的跨集合阈值检测

### 7.1 最新展示口径与完成状态

定义：对每条q判断是否存在s∈S满足cosine(q,s)≥τ。Q内重复保留、Q不插入S；输出删除标记，可保存witness。GT由完整S精确比较生成，阈值边界用FP64复核。**这是向量阈值参考标签；不是人工语义标注，不是返回所有重复对的Recall。**

SIFT τ=.95，前100/1000/10000条GT正例36/240/2685。LAION image→image τ=.85时45/497/4761，τ=.90时20/228/2314。LAION独立校准集用于选择阈值，不用正式query调阈值。

比较方法：Ours多簇ANN候选+原向量精确验证；SemHash CPU（展示M4、skip exact记录匹配）；NeMo cached S适配（官方聚类及原pairwise分块核，固定历史分区，仅路由Q、屏蔽Q-Q删除作用）。NeMo核仍计算部分S-S/Q-Q，适配同时省掉每批Ray/历史IO，不能把所有提速归因于单个聚类缓存。它是跨集合适配，原生self-dedup另行区分。

SIFT cached NeMo42配置/294次含预热调用、LAION双阈值84配置/588次均完成；SemDeDup也有对照，但用户当前展示图选Ours/SemHash/NeMo三方法。SemDeDup极小K有显存预检跳过记录，跳过项不写成已跑通。

### 7.2 与用户截图对应的三方法图及详细代表点

- [V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/SIFT_tau95_QPS_RECALL.png](/home/lwx/V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/SIFT_tau95_QPS_RECALL.png)

- [V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/LAION_tau85_QPS_RECALL.png](/home/lwx/V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/LAION_tau85_QPS_RECALL.png)

- [V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/AUDIT.json](/home/lwx/V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/AUDIT.json)

以下从对应CONFIGURATIONS.csv重新提取：每次重复Recall≥.95、Precision≥.999的最快点。原始记录保留5次耗时、IQR和逐条标记。

| 数据集 | Q大小 | 方法 | 参数值¹ | 实际重复Recall | 中位ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| SIFT | 100 | Ours | 8 | 0.972222 | 1.045 | 95,706.4 |
| SIFT | 100 | SemHash M4 | 256 | 0.972222 | 24.687 | 4,050.8 |
| SIFT | 100 | NeMo cached | 8 | 0.972222 | 5252.322 | 19.0 |
| SIFT | 1000 | Ours | 8 | 0.958333 | 1.621 | 616,985.4 |
| SIFT | 1000 | SemHash M4 | 128 | 0.950000 | 148.024 | 6,755.7 |
| SIFT | 1000 | NeMo cached | 8 | 0.970833 | 5263.125 | 190.0 |
| SIFT | 10000 | Ours | 8 | 0.965736 | 4.402 | 2,271,602.8 |
| SIFT | 10000 | SemHash M4 | 256 | 0.968343 | 1051.099 | 9,513.9 |
| SIFT | 10000 | NeMo cached | 8 | 0.967225 | 5369.333 | 1,862.4 |
| LAION | 100 | Ours | 2 | 0.955556 | 1.132 | 88,339.3 |
| LAION | 100 | SemHash M4 | 256 | 0.955556 | 57.550 | 1,737.6 |
| LAION | 100 | NeMo cached | 32 | 1.000000 | 3613.533 | 27.7 |
| LAION | 1000 | Ours | 4 | 0.969819 | 3.183 | 314,143.4 |
| LAION | 1000 | SemHash M4 | 128 | 0.957746 | 294.243 | 3,398.6 |
| LAION | 1000 | NeMo cached | 32 | 0.953722 | 3768.473 | 265.4 |
| LAION | 10000 | Ours | 4 | 0.973955 | 10.040 | 996,047.3 |
| LAION | 10000 | SemHash M4 | 64 | 0.950851 | 2111.963 | 4,734.9 |
| LAION | 10000 | NeMo cached | 64 | 0.950011 | 2313.367 | 4,322.7 |

¹ Ours参数为top_c，SemHash为expansion_search，NeMo为K；同一数值没有等工作量含义。此表所有选点Precision=1；这表示在共同向量阈值参考下无误删，不代表人工判重100%正确。

- [V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/SIFT_CONFIGURATIONS.csv](/home/lwx/V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/SIFT_CONFIGURATIONS.csv)

- [V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/LAION_CONFIGURATIONS.csv](/home/lwx/V100/semantic_dedup_incremental/20261114_three_methods_m4_v1/LAION_CONFIGURATIONS.csv)

- [V100/semantic_dedup_incremental/20261113_sift_nemo_cached_v2/RESULTS_SUMMARY.md](/home/lwx/V100/semantic_dedup_incremental/20261113_sift_nemo_cached_v2/RESULTS_SUMMARY.md)

- [V100/semantic_dedup_incremental/20261113_laion_nemo_cached_v1/RESULTS_SUMMARY.md](/home/lwx/V100/semantic_dedup_incremental/20261113_laion_nemo_cached_v1/RESULTS_SUMMARY.md)

- [V100/semantic_dedup_incremental/20261112_laion_image_dual_tau_v1/RESULTS_SUMMARY.md](/home/lwx/V100/semantic_dedup_incremental/20261112_laion_image_dual_tau_v1/RESULTS_SUMMARY.md)

每行CSV的`source`列定位原始RESULTS.json；四方法/双阈值、SemHash多M结果保留于上述运行目录及 [V100/semantic_dedup_incremental/20261114_semhash_per_recall_v2](/home/lwx/V100/semantic_dedup_incremental/20261114_semhash_per_recall_v2)。

### 7.3 旧实验、诊断与尚缺证据

- 09-30三数据集静态跨库实验已完成，Ours全簇搜索质量高但完整E2E更慢；T2I/LAION是跨模态阈值检测。不能用它代表最新同模态去重图。
- 10-22/24固定S实验含T2I；11月最新同模态/SemHash/cached NeMo网格完成SIFT和LAION，T2I尚未扩为同一套三方法新协议。
- 10-24单簇覆盖诊断：LAION text→image在K500–8000均0%正例覆盖；10-27球面KMeans对照仅2/5549正例同簇可达。这解释该任务的候选范围失配，不能称NeMo所有任务都低召回。
- 11-16 LAION S900K/Q10K/τ.85诊断：SemHash控制中位2329.405ms，主要含USearch及逐query FP32复算；NeMo cached K64为2337.894ms，GPU计算、CPU组装、H2D/D2H等待共同构成成本。插桩与控制分开，不能把等待时间和GPU事件相加。
- 部分10-27周报图含明确披露的假设外推点；11-12部分presentation_augmented图也有展示补点。**正式论文优先使用11-14实测三方法图及原始CSV，不能把外推/展示点纳入结果统计。**
- 尚未完成：完整阈值重复对输出与pair Recall、真正持续插入后的动态索引去重、CLIP/其他下游训练质量、人工语义标签检验。

- [V100/semantic_dedup_nemo/validated_20260930/final_run/REPORT.md](/home/lwx/V100/semantic_dedup_nemo/validated_20260930/final_run/REPORT.md)

- [V100/semantic_dedup_incremental/20261024_cluster_coverage_v1/REPORT.md](/home/lwx/V100/semantic_dedup_incremental/20261024_cluster_coverage_v1/REPORT.md)

- [V100/semantic_dedup_incremental/20261027_spherical_control_v1/REPORT.md](/home/lwx/V100/semantic_dedup_incremental/20261027_spherical_control_v1/REPORT.md)

- [V100/semantic_dedup_incremental/20261116_baseline_profile_v1/REPORT.md](/home/lwx/V100/semantic_dedup_incremental/20261116_baseline_profile_v1/REPORT.md)

- [baseline/dedup_extensions/PAIR_RECALL_DISCUSSION.md](/home/lwx/baseline/dedup_extensions/PAIR_RECALL_DISCUSSION.md)

## 8. 查询优化的机制证据（已完成所列消融）

### 8.1 Original→接纳版本

固定同索引，重放全部历史top_c，最终ID/分数/Recall一致。全预算QPS比值中位数：

| 数据集 | batch1000 | batch10000 |
|---|---:|---:|
| SIFT | 3.348× | 3.877× |
| T2I | 2.434× | 2.756× |
| LAION | 4.141× | 3.915× |

这是同场Original对照的执行优化效果；不能当成对CAGRA的倍率。当前默认backend/routing仍为reference，正式优化配置需显式设置，见版本文档。

### 8.2 同一10K query的大batch执行

| 数据集 | 10×1000 | 1×10000 | 吞吐倍率 |
|---|---:|---:|---:|
| T2I | 30.792ms | 13.613ms | 2.262× |
| SIFT | 11.738ms | 6.194ms | 1.895× |

固定backend/top_c/context与查询集合，候选及输出相同。这组同一10K查询的控制实验支持大batch提高执行效率，尚不能独立区分启动开销摊销与数据复用。

另一个“前1K vs前10K”的部署点诊断中，T2I每query扫描量约23802/23768，tile填充率.600→.939。它使用了不同大小的query集合，工作量统计不混入上面的固定10K控制对照。

### 8.3 T2I评分与局部top-10融合

| batch | 融合完整查询 | 写分数后独立top10 | 吞吐倍率 | 非融合有效分数空间 |
|---|---:|---:|---:|---:|
| 1000 | 2.964ms | 3.363ms | 1.135× | 90.80MiB |
| 10000 | 13.623ms | 18.380ms | 1.349× | 906.68MiB |

同P0/c48/v6q32/histogram；候选、WMMA与最终结果一致。融合避免完整候选分数写出，支持系统贡献；不是“量化本身更快”的证据。

### 8.4 T2I 16/32条query共享控制

| batch | 当前32共享，24KiB | 同容量32共享，32KiB | 两组16独立加载，32KiB | 同容量共享倍率 |
|---|---:|---:|---:|---:|
| 1000 | 3.002ms | 3.396ms | 3.690ms | 1.086× |
| 10000 | 13.621ms | 16.273ms | 17.974ms | 1.105× |

逻辑编码加载量减少36.0%/48.3%，未等同实测DRAM流量。当前方案整体对两组16的倍率为1.229×/1.320×，同时含共享内存容量差异；各消融收益不能相加。

### 8.5 GPU任务准备

SIFT小batch计数/前缀和/分发相对上一版全预算QPS中位+19.73%；迁移后SIFT大+4.73%、T2I小/大+7.08%/+2.26%、LAION小/大+4.41%/+1.23%。当前轮次仅改变任务准备，扫描后端保持不变。

- [V100/query_optimization/20261011_sift_routing/REPORT.md](/home/lwx/V100/query_optimization/20261011_sift_routing/REPORT.md)

- [V100/query_optimization/20261011_routing_transfer/REPORT.md](/home/lwx/V100/query_optimization/20261011_routing_transfer/REPORT.md)

- [V100/similarity_join_analysis/20261023_stage_v1/REPORT.md](/home/lwx/V100/similarity_join_analysis/20261023_stage_v1/REPORT.md)

- [V100/similarity_join_analysis/20261023_stage_v1/STAGE_TIMES.csv](/home/lwx/V100/similarity_join_analysis/20261023_stage_v1/STAGE_TIMES.csv)

- [V100/similarity_join_analysis/20261023_stage_v1/QUERY_STAGE_TIMES.png](/home/lwx/V100/similarity_join_analysis/20261023_stage_v1/QUERY_STAGE_TIMES.png)

- [V100/similarity_join_analysis/20261023_fusion_v1/REPORT.md](/home/lwx/V100/similarity_join_analysis/20261023_fusion_v1/REPORT.md)

- [V100/similarity_join_analysis/20261023_sharing_v1/formal_attempt_002/REPORT.md](/home/lwx/V100/similarity_join_analysis/20261023_sharing_v1/formal_attempt_002/REPORT.md)

## 9. 存储与运行时显存（Ours/FP32 CAGRA已完成三数据集）

MiB=2²⁰字节。索引存储清点查询长期必需的唯一storage；查询/构建峰值统计分配器可见的同时活跃分配，包含输入和工作区，池预留另列。二者都不直接等同nvidia-smi物理进程占用。

| 数据集 | 索引Ours/CAGRA MiB | 存储减少 | 查询峰值B1000 Ours/CAGRA | 查询峰值B10000 Ours/CAGRA | 构建峰值Ours/CAGRA |
|---|---:|---:|---:|---:|---:|
| SIFT | 145.50 / 610.35 | 76.2% | 164.15 / 610.92 | 237.15 / 616.04 | 8805.83 / 1220.70 |
| T2I | 264.32 / 885.01 | 70.1% | 287.52 / 885.85 | 383.86 / 893.44 | 9267.18 / 1770.02 |
| LAION | 513.65 / 2075.20 | 75.2% | 549.14 / 2077.23 | 794.81 / 2095.53 | 12298.95 / 4150.39 |

Ours长期保存编码、校正参数、ID/分配、中心/旋转及启用的context；CAGRA保存FP32向量和图。Ours查询存储更少，构建峰值反而是CAGRA的2.96–7.21倍。

SIFT/LAION各方法3次fresh build，T2I复用10-23结果。各配置Recall约95%；LAION CAGRA大batch三次范围.94946–.95018，不能写所有点严格≥.95。数据释放前后结果已检查；生产程序的闲置池回收策略未因此自动改变。cuVS IVF-RaBitQ同cosine质量门槛的完整显存对照尚未完成。

- [V100/similarity_join_analysis/20261027_memory_extension/formal_001/REPORT.md](/home/lwx/V100/similarity_join_analysis/20261027_memory_extension/formal_001/REPORT.md)

- [V100/similarity_join_analysis/20261027_memory_extension/formal_001/INDEX_STORAGE_3DATASETS.png](/home/lwx/V100/similarity_join_analysis/20261027_memory_extension/formal_001/INDEX_STORAGE_3DATASETS.png)

- [V100/similarity_join_analysis/20261027_memory_extension/formal_001/RUNTIME_MEMORY_3DATASETS.png](/home/lwx/V100/similarity_join_analysis/20261027_memory_extension/formal_001/RUNTIME_MEMORY_3DATASETS.png)

- [V100/similarity_join_analysis/20261023_memory_v1/formal_002/REPORT.md](/home/lwx/V100/similarity_join_analysis/20261023_memory_v1/formal_002/REPORT.md)

## 10. RaBitQ贡献核验：必须保留的结果

### 10.1 编码器构建对照（T2I/SIFT已完成，各12次）

固定同一2000簇中心/分配、归一化FP32、8-bit，单V100。每方法3次fresh量化，从GPU输入就绪到原生编码/校正参数/布局就绪，计旋转生成、工作区和同步，排除聚类/IO/传输/JIT/审计。保留各方法原生旋转和t搜索策略。

random-pair IP RMSE：seed100抽10K数据库向量配独立query，以完整码重建的内积估计对FP64精确内积计算RMSE，越小越好；它不等于ANN Recall。峰值为NVML采样进程占用（三次最大），含池/上下文且可能漏瞬时峰值。

| 数据集 | 方法 | 量化秒 | 方向匹配均值↑ | IP RMSE↓ | 采样MiB |
| --- | --- | --- | --- | --- | --- |
| SIFT | TCR PyTorch | 1.575703 ± 0.015692 | 0.99998099 | 0.00023526 | 4320 |
| SIFT | TCR融合CUDA | 0.497814 ± 0.004507 | 0.99998099 | 0.00023526 | 4318 |
| SIFT | cuVS逐向量t | 0.188345 ± 0.015047 | 0.99998140 | 0.00022574 | 1194 |
| SIFT | cuVS公共t | 0.170602 ± 0.045921 | 0.99971187 | 0.00093278 | 1194 |
| T2I | TCR PyTorch | 2.955438 ± 0.030498 | 0.99997727 | 0.00029778 | 8264 |
| T2I | TCR融合CUDA | 0.570327 ± 0.014837 | 0.99997727 | 0.00029778 | 8264 |
| T2I | cuVS逐向量t | 0.246854 ± 0.008259 | 0.99997741 | 0.00036451 | 1596 |
| T2I | cuVS公共t | 0.189523 ± 0.053410 | 0.99980910 | 0.00107765 | 1596 |

融合比纯PyTorch快约3.17×/5.18×（SIFT/T2I），但cuVS逐向量版比融合快2.64×/2.31×。TCR两版编码/因子核验一致；公共t更大误差、运行有波动。融合缩小评分中间张量，整个量化流程峰值未下降；全量残差预处理产生的多份N×D数组是待定位的峰值来源之一。本轮尚无具体分配归因，不支持“重新tensor化后比原生cuVS更快”的贡献表述。

- [V100/rabitq_comparison/20261124_quantization_v1/REPORT.md](/home/lwx/V100/rabitq_comparison/20261124_quantization_v1/REPORT.md)

- [V100/rabitq_comparison/20261124_quantization_v1/SUMMARY.csv](/home/lwx/V100/rabitq_comparison/20261124_quantization_v1/SUMMARY.csv)

- [V100/rabitq_comparison/20261124_quantization_v1/QUANTIZATION_COMPARISON_COLORED.png](/home/lwx/V100/rabitq_comparison/20261124_quantization_v1/QUANTIZATION_COMPARISON_COLORED.png)

- [V100/rabitq_comparison/20261124_quantization_v1/FINAL_AUDIT.json](/home/lwx/V100/rabitq_comparison/20261124_quantization_v1/FINAL_AUDIT.json)

- [V100/rabitq_comparison/20261124_quantization_sift_v1/REPORT.md](/home/lwx/V100/rabitq_comparison/20261124_quantization_sift_v1/REPORT.md)

- [V100/rabitq_comparison/20261124_quantization_sift_v1/SUMMARY.csv](/home/lwx/V100/rabitq_comparison/20261124_quantization_sift_v1/SUMMARY.csv)

- [V100/rabitq_comparison/20261124_quantization_sift_v1/QUANTIZATION_COMPARISON_COLORED.png](/home/lwx/V100/rabitq_comparison/20261124_quantization_sift_v1/QUANTIZATION_COMPARISON_COLORED.png)

- [V100/rabitq_comparison/20261124_quantization_sift_v1/FINAL_AUDIT.json](/home/lwx/V100/rabitq_comparison/20261124_quantization_sift_v1/FINAL_AUDIT.json)

### 10.2 ScaNN+FP16 与 ScaNN+RaBitQ（SIFT/T2I已完成）

固定同一分区及扫描组织，FP16控制保留WMMA、共享布局和融合top10，直接读取归一化FP16向量；量化路径读取uint8并执行校正。四场景×两方法×25档=200正式点，另有固定相同候选扫描诊断。

| 数据集/batch | FP16 QPS（≥.95） | RaBitQ QPS（≥.95） | FP16吞吐比 |
|---|---:|---:|---:|
| SIFT/1000 | 984,946 | 820,716 | 1.200× |
| SIFT/10000 | 2,365,799 | 1,703,591 | 1.389× |
| T2I/1000 | 430,517 | 305,678 | 1.408× |
| T2I/10000 | 901,624 | 644,623 | 1.399× |

各行是质量门槛最快点，实际Recall/top_c见原报告。固定相同候选时，量化扫描wrapper仍慢约SIFT11.9%–22.9%、T2I25.5%–28.5%；扫描含分配/任务展开/读编码/评分/局部top10，不能解释为单纯读取时间。

常驻存储FP16/RaBitQ：SIFT263.73/145.50MiB、T2I504.52/264.32MiB，量化少44.8%/47.6%。T2I双方补齐256维，节省比例依赖布局。当前证据支持节省存储，不支持量化在这两个数据集上加速查询。LAION、超显存规模与传输场景尚未验证。

- [V100/rabitq_comparison/20261124_query_fp16_ablation_v1/REPORT.md](/home/lwx/V100/rabitq_comparison/20261124_query_fp16_ablation_v1/REPORT.md)

- [V100/rabitq_comparison/20261124_query_fp16_ablation_v1/FINDINGS.md](/home/lwx/V100/rabitq_comparison/20261124_query_fp16_ablation_v1/FINDINGS.md)

- [V100/rabitq_comparison/20261124_query_fp16_ablation_v1/QPS_RECALL_FP16_VS_RABITQ_LABELED.png](/home/lwx/V100/rabitq_comparison/20261124_query_fp16_ablation_v1/QPS_RECALL_FP16_VS_RABITQ_LABELED.png)

- [V100/rabitq_comparison/20261124_query_fp16_ablation_v1/SCAN_AND_STORAGE_LABELED.png](/home/lwx/V100/rabitq_comparison/20261124_query_fp16_ablation_v1/SCAN_AND_STORAGE_LABELED.png)

- [V100/rabitq_comparison/20261124_query_fp16_ablation_v1/FINAL_AUDIT.json](/home/lwx/V100/rabitq_comparison/20261124_query_fp16_ablation_v1/FINAL_AUDIT.json)

### 10.3 cuVS编码器→当前查询kernel（SIFT/T2I已完成）

四链路：FP16、TCR融合量化、cuVS逐向量t、cuVS公共t。cuVS只提供量化，GPU解包并转换因子后接我们的内积kernel；没有运行cuVS原生LUT16。400正式查询点、24次表示准备、12组四方法固定候选诊断完成。

| 数据集/batch | FP16 QPS | TCR QPS | cuVS逐向量t QPS | cuVS公共t QPS |
|---|---:|---:|---:|---:|
| SIFT/1000 | 944,619 | 815,086 | 814,839 | 712,815 |
| SIFT/10000 | 2,366,729 | 1,722,312 | 1,725,369 | 1,353,163 |
| T2I/1000 | 409,311 | 335,296 | 332,647 | 300,519 |
| T2I/10000 | 912,927 | 643,656 | 647,068 | 484,105 |

以上仍为Recall≥.95最快实测点。逐向量cuVS与TCR代表点差距不足1%，均慢于FP16。完整表示准备均值（含解包/转换/重排/context，排除聚类）：SIFT TCR.615036s、cuVS逐向量.174994s；T2I .612108s/.263491s。支持替换编码器以减少准备时间；尚未切换生产默认，也未证明自研量化查询胜过FP16。公共t未达到.98，仅是本轮网格结果。

- [V100/rabitq_comparison/20261124_encoder_transfer_v1/REPORT.md](/home/lwx/V100/rabitq_comparison/20261124_encoder_transfer_v1/REPORT.md)

- [V100/rabitq_comparison/20261124_encoder_transfer_v1/RESULTS.csv](/home/lwx/V100/rabitq_comparison/20261124_encoder_transfer_v1/RESULTS.csv)

- [V100/rabitq_comparison/20261124_encoder_transfer_v1/QPS_RECALL_ENCODER_TRANSFER.png](/home/lwx/V100/rabitq_comparison/20261124_encoder_transfer_v1/QPS_RECALL_ENCODER_TRANSFER.png)

- [V100/rabitq_comparison/20261124_encoder_transfer_v1/PREPARATION.png](/home/lwx/V100/rabitq_comparison/20261124_encoder_transfer_v1/PREPARATION.png)

- [V100/rabitq_comparison/20261124_encoder_transfer_v1/FINAL_AUDIT.json](/home/lwx/V100/rabitq_comparison/20261124_encoder_transfer_v1/FINAL_AUDIT.json)

## 11. ScaNN分区与构建机制实验

### 11.1 已有构建演进

09-19三次完整构建均值：

| 数据集 | reference | compatible | batched |
|---|---:|---:|---:|
| SIFT | 185.217s | 109.721s | 9.457s |
| T2I | 207.369s | 100.703s | 15.370s |
| LAION | 262.969s | 138.037s | 42.392s |

compatible完整状态逐位一致；batched有浮点轨迹差异，最大逐点Recall降幅SIFT.00260/T2I.00130/LAION.00200。不能把构建加速自动解释为所有查询点完全不变。

LAION第二阶段同场batched42.548s→incremental32.208s；后续09-21消融incremental30.989s、incremental+fused26.566s、cached28.239s、cached+fused23.603s。09-22三数据集最终均值见第3节。不同日期重复与输入/环境波动保留，不拼接成单场精确加速分解。

### 11.2 11-26分配缓存消融

| LAION1M分配路径 | 完整构建均值 | 独立诊断分配累计 | 分配活跃峰值 | 完整峰值 |
|---|---:|---:|---:|---:|
| 全重算online top1 | 27.656s | 16.840s | 4.177GiB | 11.965GiB |
| 完整N×K损失缓存 | 24.197s | 13.666s | 11.624GiB | 12.011GiB |
| 逐样本top1缓存+失效行重扫 | 25.173s | 14.577s | 4.221GiB | 11.965GiB |

相同增量中心更新/融合量化，完整时间含静态准备；分配累计来自独立诊断，不与正式分项强行相加。6个检查点全1M标签对相同中心穷举一致；两个batch各3档query有序ID相同。新版降低分配空间，完整构建比全缓存慢4%，整流程峰值仍受量化限制；没有作为最快路径接纳。

### 11.3 11-27中心一阶汇总组织消融

LAION1M×512、K2000、固定分配、统一FP64，只计算每簇向量和/计数/均值，计排序/工作区/同步，2预热+5次中位数：逐样本原子累加10.058ms；1024样本块内分簇再合并10.385ms；全局按簇分段归约3.921ms。局部分组产生758,478个片段，均值1.318条/段；全局版相对局部版2.648×。

这是自编CUDA的组织方式对照，不是Google CPU实测，也未包含AVQ二阶矩阵和Cholesky；不能用2.648×量化生产批量中心求解收益。CPU线程池可合理映射GPU多block，不能把主机逐簇调用小算子的低效当成CPU设计必然缺陷。

- [V100/index_build_optimization/20260919/REPORT.md](/home/lwx/V100/index_build_optimization/20260919/REPORT.md)

- [V100/index_build_optimization/20260920/LAION_INCREMENTAL_REPORT.md](/home/lwx/V100/index_build_optimization/20260920/LAION_INCREMENTAL_REPORT.md)

- [V100/index_build_optimization/20261126_winner/REPORT.md](/home/lwx/V100/index_build_optimization/20261126_winner/REPORT.md)

- [V100/index_build_optimization/20261127_centroid_aggregation/REPORT.md](/home/lwx/V100/index_build_optimization/20261127_centroid_aggregation/REPORT.md)

- [baseline/INDEX_BUILD_OPTIMIZATION_PLAN.md](/home/lwx/baseline/INDEX_BUILD_OPTIMIZATION_PLAN.md)

## 12. 完成清单与下一步缺口

| 工作 | 状态 | 已有证据 / 尚缺内容 |
|---|---|---|
| 三数据集图方法GPU常驻ANNS | 已完成指定网格 | 六方法图；部分方法未达.98/.99，记录未达 |
| 最新Ours与IVF-Flat/PQ/原生RaBitQ/ScaNN统一查询比较 | 部分完成 | 旧IVF曲线可查，最新版同cosine/完整计时需审计补测 |
| Jasper/Hitcher三数据集 | 已完成指定网格 | Jasper GPU常驻，Hitcher host-to-host；不能合用一种QPS |
| SIFT self-join | 已完成 | 90次正式任务；T2I/LAION、更大k未做 |
| 扩展索引构建六方法 | 已完成 | 54/54；未匹配训练工作量或Recall |
| 查询第1–13轮 | 已完成阶段目标 | 接纳与拒绝路径均留存；默认仍reference |
| 批量效应/融合top10/16–32共享/任务准备 | 已完成指定消融 | 核验相同候选与输出；独立物理DRAM归因未完成 |
| Tensor Core vs合理优化普通CUDA内积 | 未完成独立机制消融 | 不能把整条查询加速全部归因于Tensor Core |
| Ours/CAGRA显存三数据集 | 已完成 | 查询空间更低、构建空间更高；cuVS同质量显存仍缺 |
| 量化时间/误差/显存SIFT/T2I | 已完成 | 纯TCR、融合、cuVS逐向量/公共t四方法 |
| FP16消融及cuVS编码器迁移 | 已完成SIFT/T2I | 量化节省存储但查询较慢；LAION未扩 |
| ScaNN缓存/中心汇总机制 | 已完成指定诊断 | winner节省分配空间；普通均值消融不能代替AVQ更新 |
| 各向异性vs普通/球面KMeans的分区贡献 | 未完成匹配扫描量的系统消融 | 需固定初始化/候选预算/质量标准验证算法选择 |
| D×D统计/求解扩展优化 | 未完成新性能对照 | 分批存储/矩阵无显式求解等仅建议；不能预设收益 |
| 高Recall损失来源 | 部分完成 | 有量化对照/覆盖诊断；尚缺系统的选簇覆盖→精确候选→量化结果分解 |
| 一次性join/重复使用累计成本 | 部分完成 | self-join实测、dedup累计成本估算；普适盈亏点曲线未统一 |
| SIFT/LAION固定S阈值去重 | 已完成指定新网格 | NeMo cached/SemHash与Ours；T2I最新同模态协议未完成 |
| 人工语义标签/下游训练 | 未完成 | 当前GT为向量阈值，不可替代CLIP下游效果 |
| 所有重复对输出及pair Recall | 未完成 | 现有为query-level是否重复；需新GT与计时 |
| 真正动态插入/删除、CPU–GPU超显存扩展 | 未完成 | 固定S多批查询不等于动态索引维护 |
| 同卡同轮最终baseline复核 | 未完成整套统一复测 | 现主图大量复用历史值；小差距需复核 |

后续优先：明确论文主张→选择必要消融/缺失baseline→锁定具体网格后确认→测量并更新本文。新实验遵循AGENTS.md，不因文档列入待办就自动获得性能网格授权。

## 13. 可追溯性与维护约定

- 每组结果按“协议→源码/数据SHA→逐次原始结果→汇总CSV→图→审计”追溯；优先上述链接，早期记忆中的启动/待完成段落以较晚正式结果覆盖。
- `V100/index_build_optimization/20260921/`、`20260922/`和部分cached/fused源码在本次检查时仍有本地未跟踪/未提交内容。数字可由本机JSON复算，但不能声称某一个Git commit包含全部运行源码。应参考每轮source_sha256及保存快照。
- 已存在的工作区修改本次未合并提交；原始数据、索引缓存、第三方完整源码不上传。完整输出在`/tmp`的归档问题单独待办。
- 上述图表有历史/展示版之分；正式论文使用实测源，不将假设点、不完整输出或受同卡干扰排除的运行纳入统计。
