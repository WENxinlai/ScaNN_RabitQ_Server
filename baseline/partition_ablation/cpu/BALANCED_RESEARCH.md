# CPU balanced 分区接入调查与评估口径（2026-12-01）

## 目前结论

普通、球面、AVQ三项官方ScaNN CPU分区已完成。安装版ScaNN的greedy-balanced路径不支持；其他项目提供可用的balanced聚类源码。下列信息来自官方仓库，本轮尚未安装或运行新的聚类器，百万规模速度和内存尚待验证。

| 候选 | 官方实现内容 | 接入判断 |
|---|---|---|
| [Balanced k-Means Revisited (2023)](https://github.com/uef-machine-learning/Balanced_k-Means_Revisited) | 完整聚类；Linux make命令行、Python balkmeans接口；支持硬均衡及簇大小差上限maxdiff，输出标签和中心 | 优先检查。先核对目标、终止及输出，再做小规模正确性与资源检查，随后确认百万正式网格 |
| [k-means-constrained](https://github.com/joshlk/k-means-constrained) | 完整训练；size_min/size_max约束；OR-Tools最小费用流分配 | 安装接口方便，但不优先直接运行1M×2000；更适合小规模核验 |
| [Faiss contrib/clustering.py](https://github.com/facebookresearch/faiss/blob/main/contrib/clustering.py) | two_level_clustering(rebalance=True)按粗簇大小分配子簇数量；balanced_assignment_with_penalties在给定中心上调整分配惩罚 | 两者含义不同。固定中心分配函数不能单独标成完整balanced KMeans训练；若扩展成交替训练须披露自定义实现 |

Balanced k-Means Revisited论文为de Maeyer等，Applied Computing and Intelligence 2023，[论文](https://aimspress.com/article/doi/10.3934/aci.2023008)。官方README给出Linux编译、hard/soft balance、迭代上限与Python安装说明。优先选择表示接入候选顺序，不代表已证明其速度最好。

k-means-constrained的[实现](https://github.com/joshlk/k-means-constrained/blob/master/k_means_constrained/k_means_constrained_.py)中，`_labels_constrained`创建完整N×K距离矩阵，`minimum_cost_flow_problem_graph`用cartesian创建全部样本—中心边。1M×2000为20亿组合，仅FP32距离需8GB十进制，图结构和临时数组另计；这是源码规模估算，不是实测峰值。该版本分配使用未平方欧氏距离作为流成本，中心更新为均值；须审计这一目标与标准平方L2受约束KMeans的差别。

balanced不是单一算法：严格等容量、软惩罚和层次均衡不能当成完全相同目标。本项目GPU已有cuVS balanced/hierarchical；新CPU方法应以具体实现名称标注，并记录实际簇大小分布。不能把CPU/GPU两个balanced实现间的差异全部归因于硬件。

## 当前CPU/GPU质量口径与绘图

- 共同：T2I归一化FP32 1M×200、K=2000，独立query前1000/10000、同一精确cosine GT、k=10、25档历史top_c；主图按内积选簇。
- 覆盖率：GT的10个邻居中，所属簇进入候选簇的比例，随后对query平均。扫描量：每条query被选簇的实际成员数之和，随后平均。它包括扫描范围内的全部样本。
- 所有coverage–scan图统一x=Candidate coverage@10、y=Mean scanned vectors per query。相同覆盖率时越低表示扫描更少；相同扫描量时越靠右表示覆盖更多。
- CPU保存150点，FP32选簇及候选评分；GPU原实验FP16选簇和FP16候选扫描。不同配置原生初始化/终止规则仍需披露，官方CPU AVQ和我们的交替各向异性训练也分开标注。
- 新图`V100/partition_ablation/20261201_cpu_t2i_v1/COVERAGE_SCAN_ALIGNED.png`只交换已有CPU数据的展示方向。旧`COVERAGE_SCAN.png`、原始数据和锁定测量源码保留。生成脚本`baseline/partition_ablation/cpu/redraw_coverage.py`核对150点及原测量源码hash，审计为同目录`ALIGNED_FIGURE_AUDIT.json`。

为严格隔离分区质量，建议后续将CPU/GPU所有保存的中心与成员分配交给同一FP32评估器，统一并列规则、中心排序和GT；复用训练输出，只重算选簇、覆盖率、平均/p95扫描量。另输出top_c—覆盖率，以回答相同簇数的问题。该补充需确认具体评测网格后执行；本轮没有运行。

## 是否补QPS–Recall

分区选择动机的优先指标为覆盖率—扫描量、相同top_c覆盖率和分区准备成本。已有GPU实验已报告共同FP16查询路径的QPS–Recall，可复用。

若要验证CPU训练出的分区能否改善本项目查询，可将其输出接入同一个GPU FP16无量化查询实现，固定数据、候选打分精度、batch和计时边界；这样查询差异主要反映分区及工作量分布。此项为建议，尚未批准或运行。

CPU原生QPS回答CPU系统速度；不同库的搜索器、线程和实现会引入额外因素。当前CPU质量评估器还使用共享精确oracle，运行时间不能当作原生ANN QPS。只有论文需要CPU系统速度对照时，再独立设计正式CPU查询实验。
