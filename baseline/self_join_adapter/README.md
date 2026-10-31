# cuVS NN-Descent / Tagore GNN-Descent self-join

协议：[PROTOCOL.md](PROTOCOL.md)。首轮SIFT100K/1M结果：
`V100/similarity_join_analysis/20261031_self_join_sift/REPORT.md`。

## 入口与来源

- `runner.py`：两种图构建器、共同输出整理、精确GT、正确性检查。
- `prepare_tagore.py`：从固定官方源码生成主存输入适配与V100补丁。
- `wmma_layout.cuh` / `check_wmma_layout.cu`：V100矩阵片段映射适配及独立检查。
- `queue.py`：100K→1M后台串行，达到完整输出与质量门槛后继续。
- `archive.py`：全量返回距离的CPU FP64复算、完整数组压缩归档、来源审计。

cuVS使用现有`/home/lwx/.conda/envs/cuvs_env`，版本26.02.000；无需重新安装。
Tagore官方仓库：https://github.com/ZJU-DAILY/Tagore ，固定commit
`110d480fb483f8a60d166d3e1e34144e57d2b3a3`。
源码/编译路径位于`/tmp/lwx_self_join_20261031`，生产代码和其他baseline环境不变。

## 重建Tagore适配

```bash
mkdir -p /tmp/lwx_self_join_20261031
curl -fL https://codeload.github.com/ZJU-DAILY/Tagore/tar.gz/110d480fb483f8a60d166d3e1e34144e57d2b3a3 -o /tmp/lwx_self_join_20261031/pinned.tar.gz
tar -xzf /tmp/lwx_self_join_20261031/pinned.tar.gz -C /tmp/lwx_self_join_20261031
cd /home/lwx
python3 baseline/self_join_adapter/prepare_tagore.py
cmake -S /tmp/lwx_self_join_20261031/adapter -B /tmp/lwx_self_join_20261031/build \
  -DCMAKE_CUDA_COMPILER=/home/lwx/.conda/envs/TCR/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12 -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/lwx_self_join_20261031/build -j2
```

适配固定CUDA12.4、sm70、GCC12；pybind11头文件复用TCR中的PyTorch，Python ABI3.10。
源码固定哈希、构建日志、两个最终2048行正确性案例及WMMA/memcheck证据见
`V100/similarity_join_analysis/20261031_self_join_setup/`。

## 后台续跑

```bash
cd /home/lwx
nohup setsid /home/lwx/.conda/envs/cuvs_env/bin/python -u \
  -m baseline.self_join_adapter.queue --methods cuvs tagore \
  > /tmp/lwx_self_join_20261031/queue_resume.log 2>&1 < /dev/null &
```

已有结果按输入指纹复用，逐阶段保存；进程脱离SSH会话。状态在结果目录的`STATUS_*.json`，
异常在`FAILED_*.json`及对应日志。当前队列已经完成，无需重复启动；若修改参数/代码，使用新结果目录，保留历史。
归档执行：`/home/lwx/.conda/envs/cuvs_env/bin/python -m baseline.self_join_adapter.archive`。

本轮主机到主机完整任务时间与旧GPU常驻独立query QPS不同；不能拼入之前的ANNS查询图。

## Ours 原始 L2 接入与后续重复评测

新增协议：[L2_COMPARISON_PROTOCOL.md](L2_COMPARISON_PROTOCOL.md)。用户2026-10-31明确本轮只补Ours，两个baseline复用历史单次结果。
`ours_l2.py`实现独立L2流水线，`l2_scan.py`从已接纳q32/q64代码生成独立CUDA编译单元；
原生产cosine kernel保持不变。`check_ours_l2.py`验证局部选择、自己ID排除、精确重排和SIFT输出。
正确性结果见 `V100/similarity_join_analysis/20261031_self_join_ours_setup/REPORT.md`。

```bash
bash baseline/self_join_adapter/run_ours.sh baseline.self_join_adapter.check_ours_l2 \
  --out /tmp/self_join_l2_correctness_repeat
# 只列出队列，不启动GPU任务：
/home/lwx/.conda/envs/TCR/bin/python -m baseline.self_join_adapter.l2_suite
```

`l2_worker.py`每进程执行一次fresh任务、全量CPU FP64距离审计并保存完整输出。
`l2_suite.py`默认只调度Ours：先执行两个100K接入门槛，再执行60次1M任务；文件来源变更时拒绝续跑旧目录。
后台启动/失败后续跑命令（先检查STATUS和进程，勿重复启动运行中的队列）：

```bash
nohup setsid /home/lwx/.conda/envs/TCR/bin/python -u -m baseline.self_join_adapter.l2_suite \
  --execute --methods ours --gpu 0 > /tmp/self_join_l2_ours_queue.log 2>&1 < /dev/null &
```

状态文件位于 `V100/similarity_join_analysis/20261031_self_join_l2_formal/STATUS.json`。
2026-10-31已启动Ours-only队列；两个100K门槛通过，1M测量进行中，实际进度见STATUS。
完整输出暂存 `/tmp/lwx_self_join_l2/formal_arrays/`，JSON记录其SHA；home有空间后应转存，临时盘不视为永久归档。
测量完成后自动调用 `draw/draw_self_join_l2.py` 审计、汇总并生成 `SELF_JOIN_TIME_RECALL.png`、
`TIME_COMPONENTS.png`、`REPORT.md`、`ALL_RUNS.csv`、`SUMMARY.csv`、`AUDIT.json`。
Ours误差条为三次最小/最大值，baseline仅各一个历史实测点，不生成其参数曲线或重复误差条。

### 后续授权：两个baseline分卡正式扫描

用户随后明确同意补充baseline迭代扫描，并要求使用其他空闲GPU。
已后台启动GPU4/cuVS和GPU5/Tagore，各2/4/8/12/20轮×3次，Ours/GPU0保持运行。
新目录 `V100/similarity_join_analysis/20261031_self_join_baselines_parallel/` 中
`cuvs_gpu4/STATUS.json`、`tagore_gpu5/STATUS.json`分别记录进度，`LAUNCH.json`记录GPU/CPU及Tagore二进制指纹。
两个队列复用同一`l2_suite.py --methods cuvs/tagore`入口，但使用独立`--out`和`--arrays`，不修改运行中的源码。

另有CPU-only后台汇总程序 `draw/watch_self_join_comparison.py --watch`，等待三个队列完成，
审计90份新结果并生成 `V100/similarity_join_analysis/20261031_self_join_comparison/` 下
`SELF_JOIN_TIME_RECALL_FULL.png`、`SELF_JOIN_TIME_RECALL_HIGH_RECALL.png`、CSV和REPORT。
这组新图使用三种方法的正式重复结果，旧单点参考图保留。不同物理卡并行、共享主机资源的限制在报告明确说明。
