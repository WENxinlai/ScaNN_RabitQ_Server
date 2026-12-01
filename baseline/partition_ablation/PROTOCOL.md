# 分区目标消融与原生实现对照

2026-12-01：用户已确认的首轮 T2I 百万规模 GPU 分区实验已完成：12次fresh分区、300个查询点。结果见同名产物目录REPORT.md。CPU 原生速度对照和其他数据集尚待确定具体网格。

## 1. 要回答的问题

1. 相同输入和后续查询引擎下，各向异性分区能否用更少扫描量覆盖真实近邻？
2. 这种覆盖收益能否转化为 QPS–Recall 收益，增加多少分区训练成本？
3. 普通/球面/平衡分区分别提供怎样的质量、负载和构建成本权衡？

算法目标的选择以第1、2问为依据。CPU→GPU 的实现加速需要独立的同算法对照；比较不同目标的CPU总时间不能单独回答为何选用AVQ。
2020年的基础目标可以继续作为系统设计基础。论文价值需落实到任务覆盖效果和GPU实现，不能以年份较新作为优越性证据。

## 2. 方法分支及边界

| 分支 | 改动的内容 | 值得验证的优势 | 成本或限制 |
|---|---|---|---|
| 普通KMeans | 最小化平方L2；中心取均值 | 训练便宜、成熟实现多 | 对高分候选没有额外权重 |
| 球面KMeans | 每轮归一化中心，按内积分配 | 直接面向方向/余弦；必要基线 | 去除中心范数信息；不能先验保证更好覆盖 |
| balanced/hierarchical | 平衡负载或分层组织训练；具体约束依实现 | 减轻极大簇与GPU任务不均 | 可能改变几何分区；“balanced”不自动表示严格等容量 |
| AVQ目标分区（本项目） | 各向异性分配与线性系统中心更新 | 希望保留高内积得分，提高有限扫描下覆盖 | 二阶统计和求解比均值贵；覆盖收益必须实测 |
| SOAR（后续扩展） | 增加分配，并让残差方向互补 | 降低多次路由共同漏搜 | 增加表示、扫描与去重成本；不纳入本轮 |

普通/球面/平衡KMeans属于不同目标或约束；不能统一称为ScaNN后继。
SOAR是ScaNN相关索引改进，正式论文为NeurIPS 2023，Google在2024介绍。
单位向量间平方L2=2−2IP，所以普通L2并不天然不适合cosine；普通中心通常不是单位向量，球面基线用于检验这一差异。
当前训练T=.1与语义去重阈值是不同参数。ANNS Recall只验证检索覆盖，尚不能替代阈值去重实验。

## 3. 为什么拆分受控消融与库实现对照

### A. 受控目标消融（本轮）
ordinary/spherical/anisotropic共享实际初始中心数组，控制空簇、停止规则与后续查询。
普通/球面使用本任务PyTorch/CUDA适配器；各向异性接入现有CachedBuilder。报告名称明确标注controlled。
三者的时间代表这些实现，不能据此认定Faiss/cuVS普通KMeans较慢。原生库对照在B层补齐。

### B. 原生实现工程对照
cuVS balanced/hierarchical在本轮作为单列工程基线：本地C API convert_balanced_params只传metric和n_iters，无法沿用普通fit的外部Array初始化协议。
因此相同K与输入可控，初始化及停止规则保留原生语义。hierarchical_n_iters=100不等价于100轮全量Lloyd。

已安装Faiss CPU 1.9.0，支持spherical和init_centroids；小规模一步更新已与FP64均值核对。正式CPU/GPU库速度网格另确认。
同一Faiss环境也具备GPU接口；GPU分配的普通/球面一步更新检查已通过，见SMOKE_FAISS_GPU.json。
Faiss GPU KMeans通常以GPU索引加速分配，中心更新仍由Clustering CPU代码组织；必须标注实际CPU/GPU分工。
官方ScaNN的ApplyAvq接受现有分配后更新中心，不能自动等同于本项目完整交替AVQ迭代。历史ScaNN_CPU总索引时间包含AH等，不作为AVQ分区时间。
后续CPU比较需先导出纯分区、确认AVQ开关/目标/训练样本及终止规则；能导出后接共同查询引擎。若无法同初始条件，则单列原生参考。

## 4. 已确认的首轮正式网格

- 数据：T2I base 1M×200，已归一化FP32；独立query前1000/10000；cosine精确GT、k=10。
- K=2000，base-only全量训练，禁止混入query或抽样训练。
- 三个受控目标：同一`numpy.default_rng(100).choice`生成的2000条初始样本，保存ID及中心hash；最多100轮，Frobenius中心位移<1e-5停止；空簇保留旧中心，球面零和簇保留旧方向。
- AVQ：T=.1，当前增量统计/完整损失缓存，refresh=20，solve_batch=64，assignment batch4096/full K；不采用新winner缓存。
- 普通/球面：相同融合L2分配kernel（eta=1），GPU index_add均值更新；球面随后归一化。FP32累加顺序可能导致不同重复间细微变化，保存每次结果hash。
- 统一在最后更新后重新分配；这是本轮的明确输出规则，历史生产函数返回最后更新前标签，不混用历史索引。
- balanced：cuVS26.2原生hierarchical，平方L2，hierarchical_n_iters=100，原生初始化；预测全部样本并整理倒排。
- 每方法3次fresh partition，独立进程、同一卡、串行；每次重新计算，不能复用训练缓存计时。
- 第0次分区进入查询；其他两次保存以审计重复差异。三次固定seed用于速度稳定性，不能作为跨seed质量统计。

## 5. 时间和显存

分区时间：输入及指定初始中心已在GPU→预计算、工作区、全部迭代、最终分配、倒排排序/计数→同步。
不含文件IO、归一化、初始H2D、JIT、GT和质量审计；本轮完全不执行RaBitQ。
FP16转换、重排、查询布局准备单独计时。后续可加上分区时间报告完整FP16索引准备成本。
PyTorch统计活跃分配峰值及预留池；所有实现另采样NVML设备用量，标注采样间隔及CUDA上下文/池开销。不能把NVML采样峰值当成精确活跃分配峰值。
运行前小规模预热加载算子，数据输入后warmup资源释放；分区不预热完整1M训练。

查询时间：GPU FP32 query→FP16预处理、选簇、histogram任务准备、扫描、局部/全局top10→同步。
同一v6 q32 alias FP16 kernel、无context；2次预热+3×3平均。排除IO/H2D/D2H/GT/JIT/索引准备。
全部25档历史top_c，预算来自`V100/index_build_optimization/20260922/T2I.json`。
主图统一内积选簇；ordinary/balanced另跑L2选簇，避免共同路由掩盖原生目标的表现。
没有根据测试集挑选训练seed、T或模型。计时组CV>5%重复同点；保留所有原始组。独立进程轮流完整测量，无不同方法同卡并行。

## 6. 正确性和指标

- 小规模逐目标分配与显式FP64残差公式相符；中心更新与FP64均值/归一化均值/加权线性系统核对。
- 检查空簇保留、最终分配、完整有效标签、倒排覆盖全部样本。
- FP16内核对选中候选的FP32点积oracle核对top10边界及分数；允许同分邻居差异。
- 独立精确cosine GT来自归一化FP32全集；校验base/query hash。
- 候选覆盖率：GT top10的分配簇有多少被选中；此项无需量化且不依赖候选内排序误差。
- 最终Recall@10、QPS；扫描向量数均值/p95；簇大小分布、CV、最大值、空簇数；分区时间/迭代数/显存。
- 等召回门槛比较最快达标实测点；同时给出覆盖率—扫描量曲线。相同nprobe不等于相同扫描量。
- 早期截图.978/.967只作线索；缺少完整版本/候选量/多次结果，不作为新实验结论。

## 7. 环境、代码与产物

- TCR：`/home/lwx/.conda/envs/TCR`，受控分区和共用查询。
- cuVS：`/home/lwx/.conda/envs/cuvs_env`，需该环境lib的LD_LIBRARY_PATH。
- Faiss CPU：`/home/lwx/.venvs/semdedup_sift_20261111`，已装1.9.0；本轮仅正确性审计。
- 适配器：`controlled.py`、`native.py`；检查`smoke.py`、`query_worker.py --smoke`。
- 运行：`build_worker.py`、`query_worker.py`；`queue.py`后台串行及竞争检查；`summarize.py`汇总。
- 结果：`V100/partition_ablation/20261201_t2i_v1/`；缓存`.cache/partition_ablation/20261201_t2i_v1/`，不上传分区数组。
- 最终PNG：`QPS_RECALL.png`、`COVERAGE_SCAN.png`；表格`PARTITION_TIME.csv`，报告`REPORT.md`。
- 进程状态`PROGRESS.json`；源码hash `SOURCE_LOCK.json`记录实际代码，包括本任务前已有未提交实现。

## 8. 参考源码与后续工作

- [Faiss KMeans接口](https://github.com/facebookresearch/faiss/wiki/K%E2%80%90means-clustering)：球面开关、抽样配置及GPU分配。
- [Faiss Clustering.cpp](https://github.com/facebookresearch/faiss/blob/main/faiss/Clustering.cpp)：train_impl和post_process_centroids。
- [cuVS KMeans说明](https://docs.nvidia.com/cuvs/user-guide/api-guides/clustering-guide/k-means)：standard与balanced接口。
- 本地`cuvs_rabitq/c/src/cluster/kmeans.cpp`的convert_params/convert_balanced_params/_fit；本地源码与安装wheel版本分开记录，运行接口以wheel为准。
- [Google ApplyAvq](https://github.com/google-research/google-research/blob/master/scann/scann/trees/kmeans_tree/kmeans_tree_node.h)及[anisotropic.cc](https://github.com/google-research/google-research/blob/master/scann/scann/partitioning/anisotropic.cc)。
- [ScaNN/AVQ论文](https://proceedings.mlr.press/v119/guo20h.html)；[SOAR作者说明](https://research.google/blog/soar-new-algorithms-for-even-faster-vector-search-with-scann/)。

首轮结束后根据覆盖曲线决定是否扩SIFT/LAION、多初始种子、阈值去重正例覆盖；原生CPU和cuVS普通KMeans工程速度对照另行确认。各向异性若没有覆盖收益，论文应相应调整选择依据，不预设胜出。
