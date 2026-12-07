# 分区质量图：展示版

- 新图：`RECALL_SCAN_ALL_BATCHES.png`；旧图保留在上一级同名路径。
- 复现：在项目根目录执行 `python draw/draw_partition_quality_presentation.py`。仅CPU绘图，无新训练或查询测量。
- 来源：上一级 `ALL_POINTS.csv`，逐点核对 `<dataset>/<method>/RESULT.json`；来源SHA256及验证见 `RECALL_SCAN_SOURCES.json`。100个绘图点另存 `RECALL_SCAN_POINTS.csv`。
- 删除 SIFT/LAION 的 Warm only 和 Warm only (repeat)，并删除 GIST 的 CG3/CG5；ScaNN仅保留Full版本，其余方法保留全部真实测点，不平滑、不外推。

## 口径与阅读方法

横轴为同一套无量化全维FP16扫描器的最终 Recall@10，纵轴为每条query平均扫描向量数。统一FP32内积选簇、精确cosine GT、K=2000；各曲线四点对应 top_c=32/48/64/96。SIFT/GIST底库1M；LAION底库990448，使用严格分离的同模态image query。质量采用每配置第3次构建产出的分区。

相同Recall下，扫描量越低，表明该分区与选簇规则组合所需访问的候选更少。该图可说明分区检索质量与访问成本的权衡；实际QPS还受kernel效率及任务分布影响。横轴是最终FP16 Recall，候选覆盖率单列保存在CSV，二者不混称。

## 名称与版本

- Spherical K-Means (Ours, up to 100 iterations)：我们自有受控GPU球面实现，全量训练、最多100轮；属于历史配置，区别于阶段2A默认20轮 spherical_f1，不能直接配当前20轮耗时声称同一运行的质量与速度。
- Ordinary K-Means (GPU)：自有受控普通GPU KMeans。
- Full GPU-ScaNN (Cholesky)：完整各向异性迭代、Cholesky中心更新。
- cuVS Balanced / Hierarchical、E-means (GPU)：对应原生实现。
- 上一版含CG3/CG5的展示图与CSV保留在 `with_cg_comparisons/`；本版维持3×2版式与原有配色。

当前阶段2A各方法（包含Faiss GPU及20轮自有球面）的质量数据另见 `V100/e2e_final/presentation/PARTITION_QUALITY.csv`。本图仅重绘历史实验，不拼接不同版本。此次不需重测；若需要更密集的相同Recall比较，需另行补充搜索预算，四点间连线只辅助阅读。
