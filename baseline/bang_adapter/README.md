# BANG-InMemory：V100 接入验证

2026-09-25：三种维度的小规模建索引、GPU 查询、精确重排检查和 CUDA memcheck 已跑通。接入成本目前可控，适合继续质量验证；百万规模性能与高 Recall 覆盖尚未验证。

## 来源与环境

- 官方 BANG-InMemory：https://github.com/karthik86248/BANG-Billion-Scale-ANN ，固定 `c0ac04c4596a4a189c96173b881596ad00193cbe`。
- 官方 DiskANN 0.2：https://github.com/microsoft/DiskANN/tree/0.2 ，固定 `bc39cd06c0a1d668aaae9b97199d724438d617bf`。使用旧版是匹配 BANG 的独立 PQ 文件和 sector 索引格式。
- BANG 为 IEEE Transactions on Big Data 2025 工作；这里接入官方 In-memory 变体。
- GPU0 Tesla V100-SXM2-32GB；TCR CUDA 12.4、`-arch=sm_70 -O3`、系统 GCC 12.2 / Boost 1.74。CPU DiskANN 使用 `cuvs_bench_env` 已有 MKL，未修改任何 Conda 环境。
- 第三方源码、生成副本、二进制、原始向量和索引全部位于忽略目录 `.cache/bang/`。

## 最小适配

1. 官方 In-memory 文件缺少可选 BFS cache warmup 的定义，直接编译有三个 undefined reference。生成副本移除此可选代码块，并拒绝开启该选项（flag bit 2）。正式预热应完整运行 search，不依赖这个可选功能。
2. 生成头文件中的 D/N/MEDOID/CHUNKS/L 和固定记录长度；其余头文件保持上游版本。搜索设备函数与上游源码逐字校验一致。
3. 从 DiskANN 的 sector 文件提取恰好 N 个记录、排序有效邻居并补零到 R=64；逐行核对向量、degree、邻居 ID。PQ 坐标 permutation 必须是 identity，否则显式拒绝。
4. 加入可选输出 ID 与候选 trace，供独立 Python 验证。上游 GPU 输出为 `[rank, query]`，转成 `[query, rank]` 后评估。
5. DiskANN 仅在生成副本调整 MKL include/link 路径和补充 cstdint 编译头；不修改聚类/建图实现。

## 已完成验证

每数据集前4000条 base、前257条独立 query，128/200/512维，FP32归一化；独立 FP64 cosine GT，与归一化 L2 GT 的 top-10 集合全部一致。

固定 R=64、build L=100、4 CPU线程、PQ=32个8-bit子空间、search L=64、top10。**PQ 为32 bytes/vector，不等于 Ours 的每维8-bit。** BANG 的图记录同时存放原始 FP32 向量以执行最终重排。

- batch=1/17/257，每个独立进程运行两次：ID合法、无重复、重复结果相同。
- 最终 GPU top10 与访问候选的 FP64 距离排序一致（`rtol=2e-5, atol=2e-6`），访问数量未超过 L+120 的缓冲区容量。
- 三个维度各运行一次257-query CUDA memcheck，全部0 errors；未做 racecheck，不将 memcheck 等同于无数据竞争证明。
- 257-query Recall：SIFT 1.00000、T2I 0.95175、LAION 0.36226。这只是小规模固定配置的质量诊断，不代表百万规模效果或可达到的最高 Recall。LAION 后续必须检查候选覆盖与 PQ 精度。
- `V100/bang_setup/` 存完整日志和三份 `*_CORRECTNESS.json`。日志中上游自动打印 QPS，但此次不采用这些值作性能结论。诊断导出也在原 CLI 计时段内。

## 复现

```bash
cd /home/lwx
python3 baseline/bang_adapter/setup.py --diskann
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=4 .conda/envs/TCR/bin/python baseline/bang_adapter/check.py --dataset SIFT
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=4 .conda/envs/TCR/bin/python baseline/bang_adapter/check.py --dataset T2I
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=4 .conda/envs/TCR/bin/python baseline/bang_adapter/check.py --dataset LAION
```

检查脚本允许复用已有 PQ 文件以重复检查，不能当作 fresh build 计时器。官方附带 sift10k 包采用合并 PQ 文件格式，与这个旧版 In-memory 入口不同；本次使用项目真实数据重新生成兼容索引，未使用其预编译二进制。

## 后续工作与边界

- 先验证较高质量配置能覆盖目标 Recall，再确定正式网格。当前固定配置尤其 LAION 未达到0.85–0.99目标，不能直接据此评价查询竞争力。
- 需新增常驻 GPU 的可重复 search 接口，显式初始化每次查询状态；对照当前入口验证结果。当前 CLI 的交互式多次运行不作为可靠 API，也未提供完整清理接口。
- 官方 `Throughput (Exclude Mem Transfers)` 从时间中扣除传输，包括搜索迭代内部的 CPU/GPU控制同步；正式测量必须保留必要的内部同步，只排除初始上传和最终结果下载，并包含 PQ query lookup、搜索和 GPU 精确重排。
- 完整构建是 CPU DiskANN建图 + CPU PQ + 格式转换 + GPU准备。应记录CPU线程/型号、分阶段及总墙钟时间，不标成纯GPU建图。
- 固定R=64，L为编译期参数；当前代码线程数/候选上限要求额外校验，不能任意放大。此次仅验证L=64。
- 百万规模和batch10000的峰值显存/磁盘尚未验证。工作区包含约4GB的batch10000 Bloom过滤器及随L、D增长的缓冲区；现有约13GB磁盘余量，正式建图前须按数据集核算临时文件。
- 后续新性能范围按 AGENTS.md 先提交数据/GT、计时边界和具体参数网格给用户确认。本轮没有启动正式性能扫描。
