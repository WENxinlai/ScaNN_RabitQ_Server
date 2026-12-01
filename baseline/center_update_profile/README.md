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

## 候选性能消融：待确认

沿用T2I 1M、相同初始中心/算法参数/计时边界，比较原版、仅统计写回融合、
仅方程准备及中心写回融合、两者组合；每项3次fresh分区。
百万输出核对及独立代表更新诊断后再判断是否接纳，暂不加查询、量化或新参数。
性能网格由用户另行确认；当前仅完成候选实现和小规模正确性检查。

## 版本和数据

本轮使用工作树现有CachedBuilder和IncrementalBuilder；部分依赖属于此前尚未提交的
工作，实际hash见结果SOURCE_LOCK.json。大型trace保存在
`.cache/center_update_profile/20261201/`。本模块提交不代表全部生产依赖已经归档到Git。
正式原始计时和修正后的诊断各自保留来源，初版插桩问题及归档路径见INTERPRETATION.md。
