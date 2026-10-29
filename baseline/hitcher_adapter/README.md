# Hitcher：论文 Zenodo 版本的正确性接入

## 来源与当前范围

用户指定论文链接 <https://doi.org/10.5281/zenodo.18065757> 为唯一版本依据。
该概念 DOI 当前解析到版本 **18065758 / Init Release**；归档文件为
`Aaronchangji/Hitcher-v1.0.zip`，SHA256：

```text
250cb6dedd1df82cd09a3a8d598d74b6f3ad34828e0b596899a3ce124ae751a0
```

当前任务为**编译与小规模输出正确性验证**。百万规模正式性能网格尚未确认；此目录不会用小规模检查日志宣称 QPS 优势。
后续必须将本实现标为“官方归档＋结果输出适配”，同时披露补丁及计时范围。

源码归档、未修改解压目录及构建目录位于 `.cache/similarity_join_20261029/`，不提交第三方完整源码。
文件级来源记录在 `V100/similarity_join_analysis/20261029_integration/ZENODO_SOURCE_MANIFEST.json`。
`SOURCE_COMPARISON.json` 只记录先前来源核对，不用于选择评测版本。

## 为什么需要补齐输出

在归档的 cluster-centric 路径中发现：

1. `IVFFlatScan.cu::runIVFFlatScanTileHCC` 已计算候选距离，但调用现有局部 top-k 的语句被注释。
2. GPU 的多个查询–簇任务完成后只标记完成，返回数组尚未映射到原始向量 ID、并合并为每个 query 的最终 top-k。
3. CPU 分担路径也计算了局部候选，却未写入最终结果。
4. GPU 输出缓冲按单个 bottom batch 分配；打包多个任务时需要扩大缓冲，并完整回传所有输出行。

`result_completion.patch` 恢复作者已有局部选择函数，并补齐线程安全的 CPU 结果合并、split-cluster 局部 ID 到原始 ID 的映射、打包输出容量。
保留官方 cluster-centric 距离 kernel 和 hitch-ride 调度。GPU 缓存页数上限设为实际 split-cluster 数，避免小规模检查预占几乎整卡的无用空间。
另含当前 oneTBB/CUDA 头文件兼容修复。IP 分支修复不代表已验证 IP；本轮入口只允许 FP32、归一化向量的 L2、单 GPU、CC 路径。

后续完整查询计时必须覆盖新增选择、结果传输和合并。官方流式到达调度与有限 batch 提交的差异也应单列说明。

## 可复现步骤

在 `/home/lwx` 执行，先下载指定归档，再校验并应用补丁：

```bash
mkdir -p .cache/similarity_join_20261029
curl -L --fail --retry 3 \
  https://zenodo.org/api/records/18065758/files/Aaronchangji/Hitcher-v1.0.zip/content \
  -o .cache/similarity_join_20261029/hitcher_zenodo.zip
/home/lwx/.conda/envs/TCR/bin/python baseline/hitcher_adapter/prepare_source.py \
  --archive .cache/similarity_join_20261029/hitcher_zenodo.zip \
  --pristine .cache/similarity_join_20261029/zenodo_original \
  --work .cache/similarity_join_20261029/Hitcher \
  --manifest V100/similarity_join_analysis/20261029_integration/ZENODO_SOURCE_MANIFEST.json
cmake -S .cache/similarity_join_20261029/Hitcher \
  -B .cache/similarity_join_20261029/Hitcher/build_v100 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/home/lwx/.conda/envs/TCR/bin/nvcc \
  -DCUDAToolkit_ROOT=/home/lwx/.conda/envs/TCR \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DFAISS_ENABLE_GPU=ON \
  -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF \
  -DBUILD_SHARED_LIBS=ON -DBLA_VENDOR=OpenBLAS
cmake --build .cache/similarity_join_20261029/Hitcher/build_v100 \
  --target benchmark_stream -j 6
cmake -S baseline/hitcher_adapter \
  -B .cache/similarity_join_20261029/check_build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/home/lwx/.conda/envs/TCR/bin/nvcc \
  -DCUDAToolkit_ROOT=/home/lwx/.conda/envs/TCR \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DHITCHER_SOURCE=/home/lwx/.cache/similarity_join_20261029/Hitcher \
  -DHITCHER_LIBRARY=/home/lwx/.cache/similarity_join_20261029/Hitcher/build_v100/faiss/libfaiss.so
cmake --build .cache/similarity_join_20261029/check_build -j 2
```

选择空闲 GPU 后运行（目录每次新建，保留失败记录）：

```bash
/home/lwx/.conda/envs/TCR/bin/python baseline/hitcher_adapter/check.py \
  --binary .cache/similarity_join_20261029/check_build/hitcher_check \
  --gpu 2 \
  --output V100/similarity_join_analysis/20261029_integration/correctness_001 \
  --cache .cache/similarity_join_20261029/correctness_001
```

## 正确性判定

- 合成 FP32 归一化 base 4096 条、独立 query 65 条，维度 128/200/512，k=10。
- 每个维度检查全簇搜索、部分簇搜索、pack=1/8、CPU 分担开关，以及大簇被切分成多个存储页的情况。
- 每份已加载索引连续提交两轮，检查重复查询后的状态恢复。
- GT 用 CPU FP64，逐 query 在**实际选中簇的全部原始向量**上精确计算；全簇配置同时对应全库 GT。
- 检查 ID 有效且唯一、候选属于选中簇、返回距离误差小于 `2e-5`、全部返回项位于精确第 k 名距离加容差内。另记录严格 ID 交集比例，区分近乎同分的边界。
- 特意放入两个 ID 不同、向量相同的样本：跨集合查询必须能同时返回两者。
- CPU 开启时检查日志确实有 CPU 完成任务；仅设置开关不算覆盖该路径。
- 全簇精确匹配证明输出链路；部分簇对照验证选中候选上的 top-k，不能当作百万库的 Recall 结论。

最终状态以运行目录 `CORRECTNESS.json` 的 `status` 及报告为准，存在编译文件或部分输出不代表检查完成。

## 本轮最终状态（2026-10-29）

已完成：官方 `benchmark_stream` 与正确性入口均编译成功，最终 `correctness_002` 共30项检查通过，GPU memcheck零错误；运行前后共享库及代码哈希一致。详细结果见 `V100/similarity_join_analysis/20261029_integration/REPORT.md` 和 `AUDIT.json`。后续请使用新的输出目录复现，避免覆盖本次结果。


## 百万规模入口

正式范围见 `FORMAL_PROTOCOL.md`，当前进度见 `V100/similarity_join_analysis/20261029_hitcher_1m/PROGRESS.md`。`formal_driver.cpp`增加持久化索引准备和完整host-to-host计时，独立于原`check_driver.cpp`；`test_formal.py`先检查该入口，再运行`suite.py`。`queue.py`支持同卡断点续跑，仅继承无竞争且数值实现哈希一致的配置。原始索引和邻居输出留在`.cache/hitcher_1m/T2I/`。

恢复命令（选择未使用的输出目录，GPU2空闲后运行；正在运行的队列无需重复启动）：

```bash
/home/lwx/.conda/envs/TCR/bin/python baseline/hitcher_adapter/suite.py \
  --gpu 2 --cache .cache/hitcher_1m/T2I \
  --output V100/similarity_join_analysis/20261029_hitcher_1m/formal_new \
  --resume-from V100/similarity_join_analysis/20261029_hitcher_1m/formal_002 \
  --wait-seconds 43200 --approved
```

完成后的汇总入口：`draw/draw_hitcher_1m.py --run <最终运行目录>`。只使用已完成、质量通过且GPU监控无竞争的结果；保留全部实测点和逐次时间，未完成时不绘制假完整曲线。
