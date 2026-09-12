# ANNS 评测口径审查与已确认方案

日期：2026-09-12。状态：**用户已明确批准独立query、统一cosine/新GT和原函数查询计时，并授权开始评测。** 下文保留此前审查和提案，执行以该已确认口径为准。新结果在 `V100/anns_confirmed/`，入口 `baseline/benchmark_anns_confirmed.py`。

## 已确认的用户要求

- 当前只比较 Ours、cuVS CAGRA、GGNN。
- 固定索引后扫描搜索参数，分别报告建索引耗时和查询 QPS–Recall。
- 查询计时以 `integration_copy.py:benchmark_qps_recall_cuda_manual` 为参照。
- 重点展示实测 Recall@10 在 0.85–0.99 的点；保留完整原始数据。
- 后续实验必须先确认口径，再运行。

## 上一轮实际做了什么

1. SIFT/T2I 的 base 取100k或1M，全部归一化，每条base又作为query查询同一base。
2. CAGRA和GGNN正常调用search/query，取11个候选，搜索结束后删掉自身，输出10个其他ID；没有直接把导航图当查询结果，也没有把GT提供给搜索。
3. 从base随机抽2048条query，对整个选定base做FP32精确内积，屏蔽自身得到GT；只在这2048条上统计严格集合交集Recall@10。不是用原来的独立query文件及其GT。
4. 每次计时处理全部N个query，按1000/10000分批，并包括结果回传到CPU。三次全量运行取中位数；Recall及整图合法性检查取最后一次输出。
5. CAGRA只扫描itopk_size=32/64/128/256，其他搜索预算保持默认，包括max_iterations=0（自动）。GGNN只扫tau=0.2/0.4/0.6/0.8/1/1.5/2，max_iterations固定400。

因此，旧图是“全库self-join＋host图输出”的有限参数扫描，不是原函数口径的独立query ANNS复现。先前据此作出的优劣判断只能限定在旧设置；当前目标的优劣尚未验证。

## 原 benchmark 的实际口径

- 当前主入口读SIFT独立query文件，取前10000条，并归一化base/query；返回GPU上的top-10。
- 查询预处理（half、padding、rotation）单独计时；full_pipeline_search计粗排、bias、量化搜索、最终合并。
- `avg_time_e2e_s = avg_time_query_preprocess_s + avg_time_search_pipeline_s`；`qps = B / avg_time_e2e_s`。
- 预热2次，默认M=3组、每组N=3次，CUDA同步墙钟计时，取算术平均；计时期间关闭GC。
- 此处e2e表示完整**查询流程**，不包含建索引、磁盘读取、预先归一化、初始H2D或最终D2H，也不是纯kernel事件时间。
- `qps_gpu`排除了粗排等步骤，不能用它与其他方法的完整查询时间直接比较。
- 当前SIFT归一化搜索却读取原始L2 GT，存在度量不一致；既有exact诊断的一致率约0.992，不应把它解释为算法召回上限。

## 为什么旧图挤在高召回处

明确的问题是工作负载变化和参数扫描不足；接近1本身不能证明Recall实现出错。

- self-query进入图后可能找到其自身节点并访问已建立的局部邻接关系，与独立query的路径难度不同。不能把它直接等同论文中的外部query实验，也不能认为去掉最终自身ID就完全消除了self-query对遍历的影响。
- CAGRA最小已测预算在SIFT1M已经达到约0.99189；继续扩大预算自然主要覆盖高召回。没有测更短迭代预算，也没有记录实际遍历迭代数，尚不能把具体原因全归给数据或参数。
- GGNN论文§IV-A2的余量随当前最近距离收缩。安装源码 `src/ggnn/query/query_layer.cu:48–62` 的Euclidean实现设置 `r_xi=min(xi, best_distance_squared*tau_query^2)`。self-query找到自身后该距离为0，余量随之为0；继续调大tau可能不改变其后的余量。源码支持这一机制解释，但没有做逐query跟踪或消融，不能量化其对平台段的贡献。固定400次上限也是另一个待诊断因素。
- 原评估检查了非法ID、自身和重复ID，100k brute-force与新GT一致；这些检查能排除部分基本错误，不能证明旧工作负载就是用户要求的工作负载。

## 论文和可调参数

| 方法 | 搜索阶段参数 | 意义 |
|---|---|---|
| Ours | top_c | 探测分区数量 |
| CAGRA | itopk_size | 遍历中保留的候选数量，对应论文internal top-M |
| CAGRA | max_iterations、search_width | 迭代上限、每轮展开的父节点数量；0迭代上限在当前API中表示自动，不是零次搜索 |
| GGNN | tau_query | 停止条件的余量系数 |
| GGNN | max_iterations | 每query遍历迭代上限 |

CAGRA论文图8比较不同team_size，不表示team_size是召回值或唯一搜索预算。
论文§IV描述internal top-M和每轮父节点数p；当前cuVS API明确将itopk_size称为主要速度/精度调参项。图度数属于建索引参数，改变它须建立并标记不同索引，不能混成同一索引的搜索扫描。

GGNN论文用tau调节停止条件；附录Table6的SIFT top10配置max_iterations=400，而GloVe200/GIST为2000。此前把400套用到所有数据集只是有限试跑配置，不是完整遵循论文调参。当前安装的作者0.9.0实现也不是论文对应的release_0.5版本。

GGNN论文还区分R@k（真1-NN是否出现在返回top-k中）与C@k（两个top-k集合的交集比例）。本项目的Recall@10对应其C@10，不能直接拿论文R@10对比。论文的常规批量查询使用10000条query，GIST为1000条；这是查询集测试，不是把所有base都作query。

来源：[CAGRA论文§IV、图8](https://arxiv.org/pdf/2308.15136)，[cuVS参数](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra)，[GGNN论文§IV-A2、附录Table6](https://arxiv.org/html/1912.01059v4)，[GGNN当前参数文档](https://ggnn.readthedocs.io/en/latest/ann.html)。本方案的参数网格是拟议本地扫描，不能称为论文原样配置。

## 执行方案（下表已获用户确认）

| 项目 | 建议 |
|---|---|
| 数据与query | SIFT/T2I各1M base；使用各自独立query文件，前B条组成一次batch，B=1000/10000，与原入口方式对齐。暂不做base→base整图输出 |
| 度量与GT | 三种方法统一cosine：相同归一化FP32输入，独立query对全库重新生成精确GT，验证原GT一致性；全部B条query评估严格Recall@10，k=10 |
| Build | 从相同归一化输入驻留GPU开始，测从零建立可搜索索引；Ours包括聚类、量化、重排，另存阶段分解。文件IO/初始传输另列，不并入查询QPS；每配置3次独立计时，报告原始值及均值 |
| Query | 对齐原函数：预热2次，3×3重复和算术平均；包含必要query预处理及搜索，结果保留GPU，回传和Recall计算放到计时外 |
| 参数覆盖 | 固定索引，先做用户确认后的小规模参数预扫，再细化0.85/0.90/0.95/0.97/0.99附近的搜索预算；此预扫也属于需要确认的实验 |
| CAGRA拟议网格 | itopk_size=32/64/128/256；max_iterations=1/2/4/8/16/32/64/128及auto，min_iterations=0；search_width先1，再补2/4。先核对本地API合法性和实际生效规则；不默默接受被舍入/忽略的参数 |
| GGNN拟议网格 | tau=0/0.01/0.025/0.05/0.1/0.2/0.4/0.6/0.8/1/1.5/2；max_iterations=8/16/32/64/128/256/400/1000/2000，采用逐步扫描避免盲目笛卡尔积 |
| 图索引 | 首轮固定CAGRA degree32/intermediate64（NN-Descent builder）、GGNN k_build32/tau_build0.5/refinement2；如需调整，作为新索引单独记录构建时间与曲线 |
| 展示 | Ours/CAGRA/GGNN QPS–Recall，重点0.85–0.99；另画build耗时。原始点全保存，不伪造/强行插值出未实测召回，不为凑低召回随意损坏索引 |

用户已确认采用上述**独立query＋统一cosine/新GT＋原函数查询计时**。今后若改为base self-query，应另写协议并确认，不能自行切换。当前执行细节见 [ANNS_CONFIRMED.md](ANNS_CONFIRMED.md)。

## 此前审查时的运行状态（历史记录）

此前审查只进行源码/论文/已有JSON核对及文档维护，没有启动新性能测试。当时旧GGNN套件已退出，30份原探索JSON均标记complete；这不等于用户当前验收通过。保留旧文件用于版本追溯。确认后的新实验使用独立目录，避免混用。
