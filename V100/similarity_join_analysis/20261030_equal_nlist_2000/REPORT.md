# Ours vs Hitcher：nlist=2000 三数据集正式比较

日期：2026-10-30。测试在单张 V100 上串行完成，覆盖 T2I、LAION、SIFT，每个数据集使用 1M base 和独立 query 的前 1K、10K 条。每个正式性能点运行 3 次，报告三次中位数。

## 结果摘要

在本次固定实现和参数网格中，Ours 在三数据集、两种 query batch 上的 QPS–Recall 曲线整体高于 Hitcher。Ours 的索引准备也更快。比较使用 host-to-host 查询时间，包含每种方法完成查询所需的 CPU/GPU 协作和数据传输。

### 达到 Recall 门槛时的最快实测点

下表在每种方法已经测过的离散参数点中，选取 Recall@10 达到门槛后的最高 QPS。实际 Recall 一并列出，便于看清它们是否严格匹配。`top_c` 和 `nprobe` 是各自方法的搜索参数，不能直接视为相同扫描量。

#### Recall@10 ≥ 0.95

| Dataset | Batch | Ours：QPS（Recall，top_c） | Hitcher：QPS（Recall，nprobe） | QPS 比值* |
|---|---:|---:|---:|---:|
| T2I | 1,000 | 304.2K（0.9539，48） | 5.6K（0.9566，128） | 54.2× |
| T2I | 10,000 | 674.3K（0.9503，48） | 5.0K（0.9598，128） | 136.0× |
| LAION | 1,000 | 103.3K（0.9521，176） | 0.6K（0.9912，1024） | 169.9× |
| LAION | 10,000 | 143.6K（0.9501，180） | 0.6K（0.9913，1024） | 243.0× |
| SIFT | 1,000 | 619.9K（0.9577，40） | 14.9K（0.9515，32） | 41.5× |
| SIFT | 10,000 | 1,451.9K（0.9508，32） | 15.9K（0.9557，32） | 91.6× |

#### Recall@10 ≥ 0.98

| Dataset | Batch | Ours：QPS（Recall，top_c） | Hitcher：QPS（Recall，nprobe） | QPS 比值* |
|---|---:|---:|---:|---:|
| T2I | 1,000 | 157.5K（0.9804，160） | 2.4K（0.9835，256） | 64.5× |
| T2I | 10,000 | 251.9K（0.9805，160） | 2.9K（0.9840，256） | 87.4× |
| LAION | 1,000 | 48.4K（0.9812，512） | 0.6K（0.9912，1024） | 79.6× |
| LAION | 10,000 | 51.3K（0.9803，512） | 0.6K（0.9913，1024） | 86.9× |
| SIFT | 1,000 | 446.7K（0.9806，80） | 9.3K（0.9872，64） | 48.2× |
| SIFT | 10,000 | 679.7K（0.9816，96） | 8.7K（0.9868，64） | 77.8× |

\* 比值为两行各自最佳实测点 QPS 的相除。它适合概括所测曲线的量级，Recall 门槛选择法不保证两点的 Recall 完全相同。LAION 的 Hitcher `nprobe` 网格从 512 的约 0.918 直接跳到 1024 的约 0.991，因此 LAION 的门槛比值尤其不能解释为严格同 Recall 的速度比。全部实测点见 `ALL_POINTS.csv` 和各数据集 JSON。

### 最高实测 Recall

| Dataset | Batch | Ours（top_c） | Hitcher（nprobe） |
|---|---:|---:|---:|
| T2I | 1,000 | 0.98900（1024） | 1.00000（2000） |
| T2I | 10,000 | 0.98796（1024） | 0.99999（2000） |
| LAION | 1,000 | 0.98740（1536） | 0.99930（2000） |
| LAION | 10,000 | 0.98703（2000） | 0.99960（2000） |
| SIFT | 1,000 | 0.98670（320） | 0.99993（256） |
| SIFT | 10,000 | 0.98553（512） | 0.99987（2000） |

本轮历史 `top_c` 扫描中 Ours 最高 Recall 约 0.986–0.989；Hitcher 的 `nprobe` 扫描在更慢的高搜索预算下达到约 0.999–1.0。曲线因此显示两部分信息：Ours 在相近 Recall 的已测区域有更高吞吐；Hitcher 在本次参数网格中达到更高的 Recall 上限。没有把 Ours 未测到的 Recall 外推成数据点。

## 建索引时间

每种方法均做三次 fresh build，表中报告三次中位数，并列原始三次值。Ours 计时包含完整 base H2D、聚类分区、RaBitQ 量化、布局和当前已接纳的静态查询上下文准备；Hitcher 计时包含训练、base 分区、簇布局和索引/簇文件写出，base 文件读取在计时外。

| Dataset | Ours 三次 / 中位数 | Hitcher 三次 / 中位数 | Ours 构建快多少 |
|---|---:|---:|---:|
| T2I | 11.18 / 10.93 / 10.97 s；中位数 **10.97 s** | 42.82 / 42.71 / 45.37 s；中位数 **42.82 s** | 3.91× |
| LAION | 24.56 / 24.44 / 24.62 s；中位数 **24.56 s** | 49.17 / 54.83 / 53.67 s；中位数 **53.67 s** | 2.19× |
| SIFT | 10.52 / 9.88 / 9.87 s；中位数 **9.88 s** | 44.80 / 45.11 / 46.39 s；中位数 **45.11 s** | 4.57× |

## 评测口径与实现

- 三种数据集均使用 1M FP32 base、独立 query 文件前 1K/10K 条、cosine 精确 GT、Recall@10 和 top-10 输出。输入向量归一化；Hitcher 以 FP32 L2 排序，单位向量下与 cosine 排序一致。
- 两种方法都设置 `nlist=2000`。Ours 使用各数据集当前已接纳的 IVF-RaBitQ 聚类和搜索实现，Hitcher 使用 Zenodo 论文代码中的 IVF-Flat 聚类与 CPU/GPU 协同搜索。**簇数相同，簇中心和分区过程不相同。** Ours 扫描完整历史 `top_c` 列表；Hitcher 在同一份索引上扫描 `nprobe=1,2,4,8,16,32,64,128,256,512,1024,1536,2000`。
- 查询计时从主存中的 query batch 提交开始，到主存得到完整 top-10 ID 和分数结束。Ours 计入 H2D、预处理、选簇、任务准备、簇内搜索和局部 top-10、全局 top-10、D2H 和同步；Hitcher 计入 query 进入任务调度后的 CPU/GPU 执行、数据传输、最终合并和同步。读取数据文件、归一化、GT、输出文件写入、JIT 和索引构建不计入查询 QPS。
- 每个搜索配置预热 2 次、正式测 3 次，QPS=`batch_size / median(3次耗时)`。同一 GPU0 单卡串行运行，每次进程记录 GPU 活动与竞争检查；Hitcher 使用 16 个 worker，并限定 24 个 CPU 核心。
- 结果图：`QPS_RECALL_OURS_HITCHER_EQUAL_NLIST.png`，六个子图分别显示 `recall@10` 刻度，横轴窗口为0.85–1.00；纵轴使用QPS对数刻度，并将主刻度标为 (10^n)。Ours 有 T2I/SIFT 各50点、LAION 88点；Hitcher 每数据集26点。完整原始结果：`T2I/OURS.json`、`T2I/Hitcher/HITCHER.json`，LAION、SIFT 同理；`ALL_POINTS.csv` 包含 266 个点及有效性标记，`RECALL_TARGETS.json` 汇总 Recall 门槛下的最快有效点。

## 正确性、异常点与限制

- 三个数据集的 Ours 所有正式结果 ID 均合法、无重复，且每个配置的 ID/分数跨正式重复一致。Ours 重建出的索引指纹与各自已接纳 P0 索引一致。
- Hitcher 的有效点均通过 ID 合法性、重复 ID 检查；返回的 FP32 L2 分数对照返回的原始向量独立计算，最大绝对误差分别为 T2I `2.75e-7`、LAION `6.49e-7`、SIFT `8.26e-8`。
- LAION Hitcher 的 `nprobe=1` 对部分 query 返回 `-1` 和重复 ID：batch=1K 每个正式重复有 4 个非法 ID、3 个重复项；batch=10K 每次有 21 个非法 ID、15 个重复项。该两点在 CSV 中保留并标记 `valid=false`，没有绘入曲线或用于 Recall 门槛表。其余 LAION Hitcher 点有效。
- T2I 首轮完整结果保留；最终图采用 `Hitcher_retry1/` 的一致性重跑，因为首轮运行后为处理 LAION 无效 ID 更新过 runner，重跑使三数据集的 Hitcher 来源哈希保持一致。
- SIFT Hitcher 的第一轮在 batch=1K、nprobe=1536 检测到 GPU 被其他进程短暂占用，整轮标记失败并保留；随后在 GPU0 空闲时复用相同已构建索引完整重跑 26 个配置，重跑无竞争。图表选用完整重跑结果。LAION 也保留了最初因 nprobe=1 无效 ID 停止的失败尝试，并使用修正后的记录流程复跑。
- 这是按当前已确认实现和指定参数网格的测量。相同 `nlist` 控制了聚类数量，但没有强制相同中心、距离计算方式或算法内部工作量；方法间的 `top_c` 与 `nprobe` 也没有一一对应关系。Hitcher 的完整路径包含 CPU/GPU 协作；本次测量回答的是规定 host-to-host 工作负载下的端到端查询性能，不是纯 GPU kernel 对照。参数网格以外的最优配置尚未搜索。

## 文件索引

- 协议：`baseline/hitcher_adapter/EQUAL_NLIST_PROTOCOL.md`
- 正式入口：`baseline/hitcher_adapter/run_equal_nlist.sh`
- Hitcher runner：`baseline/hitcher_adapter/suite_equal_nlist.py`
- Ours runner：`baseline/hitcher_adapter/ours_equal_nlist.py`
- 绘图入口：`baseline/hitcher_adapter/draw_equal_nlist.py`
- 汇总图：`QPS_RECALL_OURS_HITCHER_EQUAL_NLIST.png`
- 点表：`ALL_POINTS.csv`
