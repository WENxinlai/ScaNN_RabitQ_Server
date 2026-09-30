# NeMo 静态跨数据集去重适配

协议：[PROTOCOL.md](PROTOCOL.md)。正式结果：
`V100/semantic_dedup_nemo/validated_20260930/final_run/REPORT.md`。

已有 embedding 输入；base 全部保留，只删除在 base 中有 cosine≥阈值匹配的 query。
原始 query-query/base-base 去重和增量插入不属于本任务。

## 环境和复现

使用 `/home/lwx/.venvs/nemo_curator`（Python 3.11），不替换 TCR/cuVS 环境。
已跑通本任务所需的 NeMo 原生 KMeans setup、识别和过滤阶段。
版本清单：`V100/semantic_dedup_nemo/validated_20260930/ENVIRONMENT.txt`。
主要版本为 NeMo package 1.3.0、torch 2.6.0+cu124、RAPIDS 25.10、CuPy 13.6、NumPy 2.2.6。
`run.sh` 显式设置 CUDA 12.4 toolkit 和共享库路径，部分 CUDA 库来自现有 TCR，
并限制 CPU 线程数为 8。仅激活 venv 不足以替代启动器。
本轮未验收文本 embedding/vLLM 或完整 Ray 分布式流程。

```bash
CUDA_VISIBLE_DEVICES=1 baseline/nemo_adapter/run.sh baseline/nemo_adapter/test_contract.py
baseline/nemo_adapter/run_suite.sh V100/semantic_dedup_nemo/<新的唯一目录>
/home/lwx/.conda/envs/TCR/bin/python draw/draw_cross_dataset_dedup.py V100/semantic_dedup_nemo/<新的唯一目录>
```

suite 固定物理 GPU1，LAION/T2I/SIFT 顺序执行，每个数据集先 NeMo 后 Ours，
单个方法结束后才启动下一个。重新运行前检查 GPU 是否空闲；新评测范围需按 AGENTS.md 确认。
输出目录和 `.cache/semantic_dedup/<目录名>/` 都须全新，避免覆盖和混合运行。
GPU 启动前快照保留；本轮没有全程竞争进程监控，不能保证共享主机完全无干扰。

JSON 记录源码 SHA256。Ours 调用当前工作区 batched+fused 内核，含本任务之前已有的
未提交索引优化文件；此任务不将这些文件一并提交。因此仅 checkout JSON 中的 Git HEAD
不足以逐字复现，应同时核对所有 source_sha256。已有 ANN 历史结果的运行环境与本轮不同，
不能直接将本轮 build 秒数用于替换其建索引对照表。

## 适配边界

原生 KMeans stage 的 setup 创建 cuML 模型；适配层使用单进程 fit/predict，
没有调用原生 RAFT 多 actor `_fit(multigpu=True)`、分组文件 IO 和 Ray 编排。
base-only 聚类后，NeMo 适配层在 query 所属单簇中做 query→base FP32 GEMM。
Ours 取全簇近似候选 100 个并用 FP32 原向量验证。
两条路径共同调用 NeMo 原生阈值识别与 query 过滤，写出保留 ID/embedding。
这是一组配置明确的跨库方案比较，尚不能当作等召回、等候选预算的速度对比。
