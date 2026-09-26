# BANG-InMemory 百万评测方案（用户已确认，2026-09-25）

## 数据与硬件

- SIFT/T2I/LAION 各1M base；独立 query 前1000/10000；FP32归一化、cosine精确GT，复用已确认数据/GT并检查hash。
- 同一空闲单卡V100顺序运行，当前GPU0有其他任务，拟使用GPU1。CPU DiskANN固定16线程，记录CPU型号和GPU负载。
- 本轮只运行新增BANG；Ours/CAGRA/GGNN/GANNS使用已归档历史结果，图例/说明标注日期。

## 固定构建与搜索配置

- DiskANN 0.2，R=64、build L=200、CPU16线程、PQ100 bytes/vector（100个8-bit子空间，上游上限），保留FP32原向量用于GPU重排。
- 每数据集3次独立fresh build，禁用旧PQ/graph缓存；查询使用第3次索引。每次需要的量化、CPU建图、格式转换、GPU索引准备均计入。
- 固定第3次图与PQ文件，扫描 L=16/24/32/48/64/80/96/128/160/192/224/256/320/384/448/512。
- GPU block维持官方CLI参数：PQ lookup256、邻居距离512、过滤256、重排256；排序/merge依照L。Bloom BF_ENTRIES=399887，不额外调参。
- 若运行出现容量溢出/非法结果/显存不足，记录失败并停止该配置，不截断候选或伪造QPS。不能保证百万规模每个数据集都覆盖0.99；完整原始点保留。

## 计时与正确性

- 查询：index/query已驻留GPU、工作区预分配，包含Python调用、每轮状态初始化、PQ query lookup、图遍历、内部CPU/GPU控制同步、原生FP32精确重排和GPU top10以及末尾同步；排除输入初始传输、结果D2H、编译和GT。预热2次，3组×3次同步墙钟均值。
- 完整构建：CPU原生DiskANN图/PQ生成（包含此官方CLI必需的中间文件写入/读取）、格式转换、GPU索引准备；排除数据集初次读取/归一化、生成通用输入文件、GT和编译。明确标注CPU+GPU管线及内部IO，不标作纯GPU构建。原生CLI依赖文件接口，不能宣称与其他方法的纯内存构建完全同口径；分阶段报告。
- 数据、GT、源码/二进制hash，ID合法性/无重复、完整参数覆盖及计时算术；每5秒记录GPU及竞争进程。CPU并发负载作为共享机器限制记录。
- 先完成常驻接口与官方CLI的结果核对、重复调用、CUDA memcheck，再启动正式评测。
- PQ100 bytes/vector与Ours每维8-bit压缩率不同，报告各自配置和内存，不称量化位数完全对齐。

## 输出

- 原始JSON/日志/验证/对照表放 `V100/anns_bang/`；小规模诊断保留 `V100/bang_validation/`。
- PNG QPS–Recall（recall@10/QPS、纵轴k、Ours图例、无faint raw点）、构建时间表和分阶段说明；无PDF。
- 每次fresh图/PQ的hash写入结果；仅保留必要的最后一次第三方索引在忽略缓存，移除本任务旧repeat临时文件以控制磁盘。原始数据及历史其他缓存不动。
