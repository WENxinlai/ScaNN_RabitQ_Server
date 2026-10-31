# SIFT kNN self-join 首轮接入协议（2026-10-31，用户已确认）

- 输入：SIFT base 原始FP32、D128，先前100K，质量门槛通过后完整1M；不归一化，平方L2。
- 输出：每个原始样本的10个邻居，int64主存[N,10]，无自身、非法ID、行内重复。相同向量的不同ID保留。
- GPU0单张V100；每个方法/规模独立进程串行。Tagore边界修复阶段曾在GPU1做小规模memcheck，非性能结果。CPU线程环境上限24。
- cuVS26.02.000：graph_degree64，intermediate_graph_degree128，max_iterations20，termination_threshold0.001，dist_comp_dtype=fp32。
- Tagore commit110d480fb483f8a60d166d3e1e34144e57d2b3a3：K96、D128、总20轮，两阶段各10，官方FP16缩放/计算；仅GNN-Descent，不执行Pruning/CFS。官方clock随机初始化保留。
- 主时间：原始S已在主存 → 数据转换/上传 → 完整图构建 → 去自身/无效/重复 → 原始FP32 L2候选重排 → 完整主存输出/同步。所有动态分配在计时内；文件IO、GT、打分、输出文件持久化/哈希、编译/JIT排除。
- 统一在独立1024行输入预加载算法与整理算子；测量样本重新构图，不复用预热索引。每规模每方法一次，作为接入观察值；未经多次重复不报告稳定均值。
- cuVS Python graph属性返回主存，导出与整理前的回传GPU计入主时间。Tagore构图内包含官方CPU转换与H2D，分项未拆开；为精确完成输出而额外上传原始FP32同样计时。
- GT：100K全量；1M用numpy default_rng(100)无放回固定10K样本，对完整1M计算。原始SIFT为0..255整数，FP32平方L2及内积的整数范围内精确；禁TF32。cuVS brute-force初选后穷举距离检查阈值，边界并列按ID确定；额外16行CPU FP64完整穷举。
- 主要Recall为GT ID集合交集比例，另报边界同距宽容Recall及并列行数；全部N行审核输出，所有最终返回分数用CPU FP64重算。

## Tagore适配披露

官方源码的默认sm89设置无法直接代表V100正确性。初始V100运行越界，补边界后仍仅约.302 Recall，独立矩阵检查定位到WMMA fragment直接索引架构差异。最终适配包含：

1. 主存数组入口替代文件IO；仅编译GNN-Descent相关源码，禁止调用导航图剪枝。
2. 显式D128/K96/偶数迭代数与非零首行检查，补齐临时分配释放。
3. 反向采样二分查找的空列表/尾后访问保护。
4. sm70用`wmma::store_matrix_sync`恢复逻辑矩阵，重新排列给官方后续手写坐标计算；复用已读完的new_data共享区。不改变两阶段迭代、候选规模和FP16精度。

核验：256个矩阵元素原映射248个不匹配，修复0个；2048条SIFT带16对重复向量，输出满10、无自身/重复ID，Tagore Recall=1，memcheck零错误。补丁及原失败日志均保留，适配版性能不冒充官方sm89实测。

Ours本轮未运行。后续加入Ours时需核对L2与当前cosine搜索的关系，不能直接复用旧归一化索引/独立query GT；新的具体网格另行确认。
