# 独立 query、cosine ANNS：已确认评测

2026-09-14绘图更新：后续仅输出PNG。新版 `QPS_RECALL_CLEAN.png` 使用 `recall@10` / `QPS` 坐标轴和 `Ours` 图例，只显示实测Pareto曲线，不显示浅色散点。已有 `QPS_RECALL.png` 及历史PDF保留。仅重绘新版图可运行 `/home/lwx/.conda/envs/TCR/bin/python draw/draw_anns_confirmed.py --qps-only`，不触发评测或改写其他产物。

用户于2026-09-12明确授权。只比较Ours、cuVS CAGRA、作者GGNN实现。目标为两阶段ANNS：单独比较从零建索引的耗时和固定索引的查询QPS–Recall；这轮没有输出1M节点的完整self-join图，也没有进行NeMo Curator去重。

## 数据与质量指标

| 数据集 | Base | 独立query来源 | 本轮形状 |
|---|---|---|---|
| SIFT | `SIFT/sift_base.fvecs` | `SIFT/sift_query.fvecs` | base 1M×128，前10k query |
| T2I | `Text2Image/base.1M.fbin` | `Text2Image/query.public.100K.fbin` | base 1M×200，前10k query |

三种方法使用同一份逐行L2归一化的FP32输入，记录归一化后数组SHA256。CAGRA用sqeuclidean，GGNN用Euclidean，Ours估计内积；单位向量上目标排序均对应cosine。浮点数下极近分数可能受舍入影响。

GT对全部10k独立query与全部1M base做FP32精确内积和top10（关闭TF32，query tile=128），无self屏蔽。另用32条均匀选取query的FP64精确内积交叉检查；两个数据集一致率均1.0。这是附加数值检查，不能说明所有浮点边界情况已被证明。GT缓存位于忽略目录 `.cache/anns_confirmed/`，元数据亦嵌入每份结果。

每个batch分别取前1000/10000条query，所有B条均计算 `mean(|ANN_top10 ∩ exact_top10| / 10)`。不抽样估计Recall，不因query行号等于base ID而删掉结果；输出非法ID和重复ID会被标记。GGNN论文的C@10对应本指标，其R@10不是同一个定义。

## 构建与搜索配置

| 方法 | 每次从零构建的配置 | 固定最后一次索引的搜索扫描 |
|---|---|---|
| Ours | 各向异性k-means 2000簇，最多100轮，T=.1，seed=100；RaBitQ8、floor、128个t候选、量化chunk1000；编码/ID重排 | top_c=8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,768,1024 |
| CAGRA | degree32/intermediate64，NN-Descent builder，20轮 | itopk32/64/128/256 × max_iters1/2/4/8/16/32/64/128/auto；先width1，细化补width2/4 |
| GGNN | k_build32，tau_build=.5，refinement2 | tau=.6扫描iters8/16/32/64/128/256/400/1000/2000；iters400扫描tau0/.01/.025/.05/.1/.2/.4/.8/1/1.5/2 |

图方法做两轮自适应细化：其他参数固定，在实测Recall夹住.85/.90/.95/.97/.99的相邻迭代预算间加整数中点。CAGRA再为每个阈值当前最快合格设置试width2/4。此为有限本地搜索，不代表全局最优调参或论文完全复现。CAGRA参数通过API属性回读校验，min_iters=0；Python不暴露实际运行迭代数，不能把请求上限当实测迭代数。

首轮T2I CAGRA最高Recall约0.973–0.975，用户随后明确批准将itopk扩到512/1024，继续扫描64/128/256/auto迭代与width1/2/4。复测入口先完整重复原设置；若仍未达到.99，依次扩候选池并细化，整个复测使用同一份新建索引。新的构建配置与首次相同，不能把两次运行的点混称为同一索引。此扩展只用于T2I CAGRA。工具也实现了可选GGNN tau细化，但本轮复测启动器没有启用它。

每方法独立构建3次，均从相同已归一化、驻留GPU的base开始，记录同步墙钟时间；删除前两次索引，最后一次索引用于两种batch和全部搜索预算。Ours记录partition、quantize、layout分解，完全不复用旧 `.pt` 缓存。模块导入/JIT和初始数据传输不含在build内；构建过程中为索引分配内存包含在内。

查询每设置预热2次；3组×每组3次，组边界GPU同步、`perf_counter`墙钟计时，报告每次平均延迟的算术均值，`QPS=B/mean_latency`。只含必要query预处理、搜索、GPU top10。数据读取、提前归一化、初始H2D、最终D2H和Recall均不计入。

源码补充核对：当前GGNN即使选择GPU返回，其顶层query仍先构造ResultMerger（分配两块pinned CPU缓冲区），GPUInstance内部也创建/同步CUDA事件。本轮保留这些官方API行为，计入API墙钟时间，没有用内部kernel事件时间替代。它们可能影响短batch吞吐，但未做单独消融，不能据此断言首次计时波动的原因。

Ours直接调用根目录 `benchmark_qps_recall_cuda_manual`，其 `qps` 为query half/padding/rotation独立计时均值加完整search pipeline均值的倒数；不是 `qps_gpu`。新增字段只记录原三组时间及计时外ID校验，不改kernel和计时循环。CAGRA/GGNN没有对应的旋转预处理，直接测GPU返回结果的search/query API。采用各实现正常的内存管理：PyTorch caching allocator、CAGRA RMM pool（初始256MiB，CuPy也接入RMM）；不把每次调用所需的输出分配移到计时外。CPU封装、API本身的同步和调度开销若发生在调用中，仍在计时内。

## 环境和运行

本轮为**单卡V100**，默认物理GPU0，整个套件顺序执行，不是8卡并行。Ours/GGNN用TCR（torch2.6.0+cu124、CUDA12.4），CAGRA用cuvs_env（cuVS26.02.000、CuPy14.0.1）。脚本指定conda库目录以兼容libstdc++，OMP/BLAS线程数8。

GGNN使用作者源码commit `2d03b36362bc824e37099092eabb95172ec18b64`，Python包0.9.0。安装在 `.cache/similarity_join/ggnn-python`，代码位于同级 `ggnn-src`；GCC12.2、nvcc12.4、sm70。仅为兼容CMake4与限制编译内存，将pyproject构建参数改为-j4及 `CMAKE_POLICY_VERSION_MINIMUM=3.5`，算法源码未改。启动器设置PYTHONPATH；该本地安装不随Git上传。安装细节及作者仓库见旧 [SIMILARITY_JOIN.md](SIMILARITY_JOIN.md)。

```bash
CUDA_VISIBLE_DEVICES=0 bash baseline/run_anns_confirmed_suite.sh
CUDA_VISIBLE_DEVICES=0 bash baseline/finish_anns_confirmed.sh
/home/lwx/.conda/envs/TCR/bin/python -m unittest discover -s baseline -p test_anns_confirmed.py
python3 baseline/check_anns_confirmed_results.py
/home/lwx/.conda/envs/TCR/bin/python draw/draw_anns_confirmed.py
```

套件先生成新GT（已有则校验后复用），再SIFT/T2I分别跑CAGRA、GGNN、Ours。finish脚本接续图方法复测和已批准的T2I CAGRA扩展，写RUN_SELECTION后自动验证、绘图；独立验证/绘图命令可再次用于已完成结果。完整结果跳过，未完成的输出拒绝覆盖，须先检查再选择新输出文件。单方法参数见 `benchmark_anns_confirmed.py --help`。`--replay-source` 可在相同构建配置的新索引上完整复测已有设置列表，保留原结果；不按QPS挑选重测点。

## 结果选择与解释

`V100/anns_confirmed/` 保存全部预算原始点、三次build、每点三组计时、GT元数据、实际环境、命令、起始Git提交和源文件hash。开发期间结果中的起始提交可能尚不含新runner，以记录的源码hash补充定位；源码最终与结果一起提交。可选 `RUN_SELECTION.json` 明确绘图使用的整份运行文件及选择原因，不逐点从重复运行中取最大QPS。

图中浅色点保留0.85–0.99范围的有效实测设置，实线连接同一索引上实测点的Pareto前沿；线段不代表插值实验。所有范围外点仍保留JSON。阈值表从所有实测点选择Recall≥阈值的最快点，列出实际Recall；各方法实际Recall未必完全相同，不能叫严格等召回。build图显示3次原始值、均值及样本标准差。

三组短计时仅用于本轮比较，不是跨日期稳定性或统计显著性的证明。`VALIDATION.json` 标注组间CV>20%的点，不静默删除。若出现严重波动，可按同一口径完整复测对应运行并明示保留/采用关系。

参考：[cuVS CAGRA参数](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra)、[CAGRA论文](https://arxiv.org/pdf/2308.15136)、[GGNN参数](https://ggnn.readthedocs.io/en/latest/ann.html)、[GGNN论文](https://arxiv.org/html/1912.01059v4)。
