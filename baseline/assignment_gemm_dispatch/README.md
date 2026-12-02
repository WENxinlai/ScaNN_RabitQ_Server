# 完整分区中的 FP32 内积与损失融合

本实验接续 `baseline/assignment_gemm_fusion/` 的固定输入消融，验证微小浮点差异是否改变完整迭代，以及形状切换能否将局部收益转化为完整分区收益。

## 实现

- `adapter.py:DispatchBuilder.assign`：完整 4096 行块采用既有自定义 FP32 GEMM/损失融合；尾块沿用原形状的 cuBLAS 与二维损失写入。
- `policy=tail`：所有完整块都融合。`policy=hybrid`：变化中心数不超过 1536 时融合，否则使用 cuBLAS。阈值在本轮确认前固定。
- 自定义 CUDA 实现复用 `baseline/assignment_gemm_fusion/`，64×64 输出块、深度分块8、256线程，使用 FP32 SIMT；没有改用低精度 Tensor Core。
- 全部路径保留完整 N×K 损失缓存和最终 argmin；融合消除的是内积中间矩阵写出及后续读取。
- 中心更新沿用两项融合、统计批次64、求解批次256及既有增量刷新规则。生产入口默认配置保持不变。

## 验证与复现

具体批准范围见 [PROTOCOL.md](PROTOCOL.md)。使用 `/home/lwx/.conda/envs/TCR/bin/python`，在项目根目录运行：

```bash
python -m baseline.assignment_gemm_dispatch.run smoke
python -m baseline.assignment_gemm_dispatch.run worker --mode hybrid --kind formal --repeat 0
```

运行前显式设置 `CUDA_VISIBLE_DEVICES` 到空闲 V100。以上 worker 会写入本轮固定输出目录；已有正式结果应保留，重复实验需先换用新的结果目录。`queue` 用于本轮空目录的后台串行任务，拒绝覆盖已有日志。

正式计时与逐轮数值审计分开。审计中的两个版本分别使用自己的样本分配更新中心；参考输出不覆盖候选轨迹。完整输出与源代码快照保存在忽略上传的 `.cache/center_update_profile/20261202_assignment_gemm_dispatch/`。

## 结果入口

- `V100/index_build_optimization/20261202_assignment_gemm_dispatch/REPORT.md`：三次耗时、内存及误差表。
- 同目录 `INTERPRETATION.md`：实验问题、结论及适用范围。
- 同目录 `*_audit.json`：三条100轮完整数值轨迹。
- 同目录 `*_0.json`、`*_1.json`、`*_2.json`：15次正式分区。
- `draw/draw_assignment_gemm_dispatch.py`：由已完成结果生成报告与两张 PNG，验证源代码指纹。

本轮不运行 RaBitQ 或查询 QPS。若最终中心和标签完全相同，同一查询路由下的候选集合不变；这一结论不能替代新的查询耗时测量。
