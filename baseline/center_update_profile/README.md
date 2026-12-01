# 中心更新 profiling 与隔离融合候选

已确认并完成的范围见 [PROTOCOL.md](PROTOCOL.md)。结论入口：
`V100/index_build_optimization/20261201_center_update_profile/INTERPRETATION.md`。

## 文件用途

- `run.py`：原生产路径三次正式分区、独立插桩轨迹、小规模一致性检查。
- `instrument.py`：从原函数AST插入分析作用域，不改计算表达式。
- `queue.py`：独立进程串行、空闲GPU检查、源码锁定及设备负载记录。
- `analyze.py`：从CUPTI trace关联实际CUDA kernel与CPU作用域，生成分解图。
- `fused.cu` / `fused.py`：可选统计写回、方程准备与中心写回融合；不替换生产默认。
- `test_fused.py`：融合候选正确性检查，无性能结论。

## 正确性检查

在项目根目录、确认选中的GPU可用后运行（示例为GPU5）：

```bash
PATH=/home/lwx/.conda/envs/TCR/bin:$PATH CUDA_HOME=/home/lwx/.conda/envs/TCR \
TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2 CUDA_VISIBLE_DEVICES=5 \
/home/lwx/.conda/envs/TCR/bin/python -m baseline.center_update_profile.test_fused
```

覆盖128/200/512维、两项单独启用/组合、统计量和中心逐位比较、固定标签更新、
完整迭代、空簇、非默认CUDA stream及求解回退。测试输出是固定文件路径，
重新运行前应归档旧结果。正式profiling目录已完成，勿直接重启队列覆盖来源记录。

## 候选性能消融：已确认执行

沿用T2I 1M、相同初始中心/算法参数/计时边界，比较原版、仅统计写回融合、
仅方程准备及中心写回融合、两者组合；每项3次fresh分区。
百万输出核对及独立代表更新诊断后再判断是否接纳，暂不加查询、量化或新参数。
用户已确认按上述范围继续。入口为`ablation.py`，完整协议见
`ABLATION_PROTOCOL.md`；四配置独立进程串行，先12次正式分区，再4条独立诊断轨迹。
结果在`V100/index_build_optimization/20261201_center_update_fusion/`，
完成情况以PROGRESS.json为准，汇总入口为`draw/draw_center_update_fusion.py`。

```bash
# 已有队列运行时不要重复执行；该队列使用固定结果目录。
/home/lwx/.conda/envs/TCR/bin/python -m baseline.center_update_profile.ablation queue --gpu 5
# 全部完成后生成报告及PNG（只读取保存数据，不重新测量）。
/home/lwx/.conda/envs/TCR/bin/python draw/draw_center_update_fusion.py
```

## 求解批次与工作区实验

新增 `solve_workspace.py` 将统计分组大小与线性系统求解批次分开设置。
统计仍按64簇分组；求解可以合并为256簇或全部完整批次，保留原不足64簇的尾批。
`solve_workspace.cu` 将方程直接写入调用方提供的A/rhs缓冲区；复用开关还为
Cholesky输出、解和状态提供持久工作区。库内部仍可能分配临时空间。

- `SOLVE_PROTOCOL.md`：用户确认的7配置、各3次分区与独立诊断范围。
- `test_solve_workspace.py`：18组小检查，覆盖三种维度、尾批、回退、非默认stream。
- `solve_ablation.py`：百万正式测量及第21/50/100轮独立诊断；输出与原版逐位核对。
- `draw/draw_center_solve_workspace.py`：只读取已保存结果，生成审计、报告和PNG。

结果目录为 `V100/index_build_optimization/20261201_center_solve_workspace/`。
这些实现通过隔离入口显式启用；根目录生产默认未切换。

## 版本和数据说明

本轮使用工作树现有CachedBuilder和IncrementalBuilder；部分依赖属于此前尚未提交的
工作，实际hash见结果SOURCE_LOCK.json。大型trace保存在
`.cache/center_update_profile/20261201/`。本模块提交不代表全部生产依赖已经归档到Git。
正式原始计时和修正后的诊断各自保留来源，初版插桩问题及归档路径见INTERPRETATION.md。
