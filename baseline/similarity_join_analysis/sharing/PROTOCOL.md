# 16/32条query共享候选数据消融（2026-10-23）

用户本轮已明确确认本协议。T2I1M、batch1000/10000、固定P0索引、独立query、cosine精确GT、k10、top_c48；单张空闲V100，两个batch串行。各模式保持v6 q32、128线程、histogram、无context、融合局部top10。

## 实验目的与三个对照

固定32条query一组，保留两个16query WMMA计算warp。

| 模式 | 候选编码的加载/解码 | D256动态共享内存 |
|---|---|---:|
| shared32（当前生产实现） | 两个计算warp共用一份16候选tile | 24 KiB |
| shared32_padded（容量控制） | 共用一份tile，预留与private16相同容量 | 32 KiB |
| private16 | 两组64线程分别加载/解码一份tile，各供一个计算warp | 32 KiB |

- shared32_padded vs private16：相同block、矩阵计算、共享内存容量，观察复用一份tile相对分别加载的效果。
- shared32 vs shared32_padded：评估额外共享内存容量带来的变化，防止把容量/驻留变化全部误称数据复用收益。
- shared32 vs private16：当前整体组织相对这个对照的效果。
- 尾组不足16query时，private16不加载第二份无用途数据。各warp仍处理原先同一16行，WMMA运算量及精度不变。所有线程数/任务数/候选顺序/融合top10相同。
- 本实验仅回答共享粒度从16到32的作用，不能作为单query与多query的完整对照。后续单query实现需同时考虑矩阵效率与任务并行，不能用空矩阵填充制造低效对照。

## 计时、质量和证据

预热2次＋3×3，正反序；组波动超过8%再反序检查一次，保留全部组。完整连续查询墙钟包含预处理/选簇/元数据/任务路由/全部动态分配/扫描/最终GPU top10，排除IO/共同归一化/传输/GT/JIT/build。无新增静态缓存；生产kernel不改。

P0七张量指纹不变；局部/最终ID、分数、Recall及候选集合一致。合成覆盖空簇、短簇、长簇、query尾组（1/17/65）和同分。新增CUDA使用memcheck检查。正式计时与event/CUPTI分开。

记录阶段耗时、CUPTI扫描时间和kernel资源、动态共享内存字节及逻辑候选编码加载量。逻辑字节按各簇真实query数与簇长度统计，不等于DRAM物理流量；重复请求可能命中缓存。即使同共享容量，指令/寄存器/加载线程分工仍会变化，结论不能全部归因于单一硬件因素。

不重扫历史曲线、不重测CAGRA、不扩展其他数据集；GPU换卡情况和其他卡负载如实记录，不将两轮绝对时间直接做加速比。

## 复现

在TCR环境设置CUDA_HOME/PATH/LD_LIBRARY_PATH/PYTHONPATH及空闲CUDA_VISIBLE_DEVICES。

```bash
python -m baseline.similarity_join_analysis.sharing.test_sharing --output <新目录>/CORRECTNESS.json
python -m baseline.similarity_join_analysis.sharing.run --output <同目录>/T2I.json
python -m baseline.similarity_join_analysis.sharing.summarize --results <同目录>
```

`sharing.cu`首行标记原v6源码SHA；实验不注册到生产dispatch。最终报告按目的、对照、结果、原因、结论边界和下一步逐项解释，避免只列加速比。

## GPU排队与自动归档

当前八卡任务频繁切换，正式启动前的GPU2/6空闲窗口均被其他作业占用，记录保留。`queue.py`可脱离终端等待两次相隔15秒的空闲采样，再在同一卡串行运行全部网格；不终止其他作业。每次尝试使用新的`formal_attempt_NNN/`，受同卡竞争干扰的尝试保留但不生成成功结论。其他正确性/运行错误直接停止并记录，不能反复重试筛出成功结果。

`QUEUE_STATUS.json`记录真实队列状态；完成后`RESULT_POINTER.json`指向最终REPORT和PNG。默认最多等待12小时，超时明确记`waiting_timeout`。完成报告前必须通过源码/候选/质量/独占GPU采样审计。成功后仅同步本结果目录；发现其他暂存工作或分支变化则停止自动Git操作，保留现场。同步记录在`.cache/sharing_ablation/<运行目录名>_git_sync.json`。
