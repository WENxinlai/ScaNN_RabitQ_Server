# GPU-ScaNN 分区优化

本目录与根目录生产入口隔离。技术目标见用户提供的
`gpu_scann_partition_opt_spec.md`，执行澄清见 `PROTOCOL.md`。

## 第一阶段：已授权 A2/A5

- `solvers.py`：与现有更新方程一致的 matrix-free CG（跨簇热启动）、沿rhs方向秩1近似；调用真实分组/缓存 Cholesky 的适配器。
- `test_solvers.py`：显式FP64方程、有限步下降、空簇、零rhs、原更新器对齐。
- `bench_solvers.py`：一个独立进程测一个方法/数据集，预热1次＋3次；质量检查在计时外。
- `run_stage1.py`：单卡后台串行队列，保存进度、输入指纹与源码指纹。
- `summarize_stage1.py`：CSV、Markdown、PNG和输入一致性审计。

环境：`/home/lwx/.conda/envs/TCR`，PyTorch 2.6/CUDA12.4，V100。

```bash
cd /home/lwx
export PATH=/home/lwx/.conda/envs/TCR/bin:$PATH
CUDA_VISIBLE_DEVICES=6 python -m baseline.partition_opt.test_solvers --device cuda
python -m baseline.partition_opt.run_stage1 --gpu 6
python -m baseline.partition_opt.summarize_stage1
```

后台运行使用 `subprocess.Popen(..., start_new_session=True)` 并将stdin设为DEVNULL；
本轮PID及日志在 `V100/partition_opt/QUEUE_PID`、`QUEUE.log`。
已有结果不应直接重复覆盖；重测应另建run目录或先归档。

每方法结果保存为 `V100/partition_opt/A2/<数据集>/<方法>/RESULT.json`、
`A5/<维度>/<方法>/RESULT.json`。Cholesky参考中心在
`.cache/partition_opt/`，不提交到Git。

## 第二阶段：入口准备，正式网格待确认

- `trainer.py`：base-only子采样、球面热启动、有限步各向异性精修、停止条件和最终全量分配；另有受控普通/球面/full ScaNN路径。
- `bench_partition.py`：3次fresh分区、统一全维FP16扫描、覆盖率/Recall/扫描量；明确分区与布局成本。
- `test_trainer.py`：小规模终止后标签、倒排完整性、FP16输出核验。

E-means 与 cuVS 原生适配将复用 `baseline/emeans_avq/partition.py` 和
`baseline/partition_ablation/native.py`；需在下一阶段确定参数、环境与GPU内存计量范围。
尚未将这些原生方法的旧结果混入当前实验，也未启动A1/A3/A4正式百万测试。

## 解释约定

固定分配下的中心接近不代表完整迭代Recall已经验收；短步CG改变求解精度，
子采样与warm/refine改变训练路径，都需要第二阶段质量验证。
`mean_scanned_vectors@目标` 取网格中真实达标点；未达标记为空，不插值或外推。
FP16最终Recall与候选覆盖率分别报告。
"省去K×D×D"指矩阵缓存；真实matrix-free实现还有输入、O(N)权重和分块临时数据。

## 2026-12-05 完成状态

A2/A5的36组配置、108次更新全部完成；结果与逐项解释：
`V100/partition_opt/REPORT.md`、`INTERPRETATION.md`、`COMPLETION.json`。
新增峰值相对预热后计时基线计算，该基线可能含库持久工作区。
第二阶段的GIST零向量训练/分配规则及原生基线接入仍待完成；当前仅有小规模入口检查，不能据此声明端到端验收。
