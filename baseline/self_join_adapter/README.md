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
