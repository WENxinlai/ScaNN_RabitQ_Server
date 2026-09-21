# 索引加速实现与复现

本轮依据 [优化计划](INDEX_BUILD_OPTIMIZATION_PLAN.md) 实施。用户于 2026-09-19 明确授权按计划实现和测试，并要求缩短完整构建时间、保持当前 QPS–Recall。现有搜索和量化公式保持原样。

**最新验收澄清：** 索引不要求逐位一致，允许数学等价实现带来的数值差异；最终 QPS–Recall 不退步或更好仍是要求。第一轮三数据集已全部完成，结果见 [报告](../V100/index_build_optimization/20260919/REPORT.md)。Batched 显著缩短构建时间，但部分 Recall 点有回退，仍属实验路径。

## 入口

`scann_indexing.kmeans_anisotropic_memory_efficient` 增加 keyword-only `backend`，原调用接口兼容：

```python
centers, assignments, inverted, losses = kmeans_anisotropic_memory_efficient(
    data, 2000, max_iters=100, T=0.1, tol=1e-5,
    backend="cuda_compatible",
)
```

- `reference`：原实现，当前默认值。保留基准路径，CUDA 不可用时不会自动选择新后端。
- `cuda_compatible`：缓存固定范数和权重；FP32 GEMM 后在 CUDA 内计算损失并归约最优簇；保留原 GEMM 形状、逐簇统计/求解形状和更新顺序；批量回传边界与错误状态，避免逐簇边界标量读取。仍保留 Cholesky→solve 回退及空簇旧中心。
- `cuda_batched`：在同一数学公式下分桶填充样本、批量统计和求解。浮点归约和库实现会变化，当前属于实验路径，不能直接用其速度替代已通过质量检查的路径。
- `cuda_incremental`：缓存每簇统计，以迁移行的signed batched GEMM更新，只求解受影响簇；每20轮或迁移量超过1/8时完整重算。新增K×D×D FP32存储计入构建。LAION百万评测已完成，32.208s，仍慢于历史CAGRA，查询有小幅变化；详见计划第10.3节。

优化后端要求 contiguous CUDA FP32 输入。实现位于 `baseline/index_build_kernels/`，JIT 按 `TORCH_CUDA_ARCH_LIST=7.0` 编译至 PyTorch 缓存目录；不使用 fast-math，损失 epilogue 显式控制 FP32 运算次序。`load_extension()` 可在正式计时前显式调用，首次编译单独记录。

`diagnostics={}` 可记录优化路径每轮 assignment/update、shift、空簇及 fallback；其同步会影响耗时，只用于诊断，不在正式性能测试中开启。

## 测试口径与命令

同一数据集在同一卡上依次测试 reference、cuda_compatible、cuda_batched；每版三次 fresh build，查询使用第三次索引。三个数据集分别使用 GPU1/2/4，以免相互占用同一卡；共享主机负载和运行先后顺序仍可能影响计时，结果记录实际 GPU 信息。

输入为 LAION/SIFT/T2I 各 1M，使用已有归一化和独立 query 的 cosine 精确 GT，并检查 data hash。构建固定 K=2000、T=.1、seed=100、max_iters=100、tol=1e-5、8-bit floor、128 个量化候选。新增预计算、分组和工作区准备都在 build 内；读取/初始 H2D/GT/JIT 不在 build 内。

查询重放各数据集历史 Ours JSON 的全部 `top_c`，两种 batch 分别取原独立 query 前 1000/10000 条；直接调用未修改的 `benchmark_qps_recall_cuda_manual`，预热 2 次、3×3 平均。所有点保存，不用删掉不利参数点来宣称回归通过。

```bash
# 脚本内部使用 TCR，设置已有 CUDA/Ninja 的路径。
CUDA_VISIBLE_DEVICES=1 bash baseline/run_index_build.sh \
  --dataset LAION --batch-size 16384 --cluster-tile 2000 --solve-batch 128 \
  --output V100/index_build_optimization/NEW_RUN/LAION.json
```

SIFT/T2I 使用相同命令更换 `--dataset` 和新输出路径。上述 tile 参数用于 batched 路径；compatible 在配对 runner 中固定为原 1000/500。结果存在时拒绝覆盖。

数值测试入口 `baseline/test_index_build.py --output <new.json>`，需要 TCR、GPU 和与启动器一致的编译环境。覆盖 128/200/512 维、非整 tile 尾部、空/单样本簇、跨中心块 tie、NaN chunk 的原更新行为、非默认 stream、非正定矩阵 solve 回退，以及相同初始化下的四轮迭代。

`diagnose_index_build.py` 是 LAION 1M 首轮成本与数值诊断。`diagnose_cpp_update.py` / `centers.cpp` 是独立 C++ 调度原型，尚未接入正式后端；单次诊断不能当作完整构建收益。

## 验收证据

正式 runner 除逐点 Recall/QPS 外，还对 reference 与优化后的旋转矩阵、旋转中心、codes、scales、norms、原始 ID、assignments 做完整逐位比较。CPU 保存 reference 快照，避免人为增加优化版的 GPU 峰值显存。

三组测试全部完成后，用 TCR 执行：

```bash
python draw/draw_index_build_optimization.py V100/index_build_optimization/NEW_RUN
```

输出 `REPORT.md`、逐点 `QUERY_COMPARISON.csv`、`BUILD_TIME.png` 和 `QPS_RECALL_CLEAN.png`。原 JSON 记录三次构建、阶段耗时、原始计时组、配置、GPU 和源码 hash。只生成 PNG，保留所有历史数据。

逐位相同的可搜索状态说明输入内容保持一致；QPS 仍须检查实测波动。batched 若出现 Recall 或吞吐回退，继续保留为实验选项，不能通过较宽容差自动替换默认实现。构建时间与 CAGRA/GGNN 的历史比较须明确标注日期；本轮配对测试主要证明优化前后的变化。

## 第二阶段入口（2026-09-20 已确认性能口径）

`baseline/test_incremental_build.py --output <new.json>` 为独立GPU正确性测试，必须直接运行脚本；`python -m unittest` 不会运行其中的 `check()`。原有 `test_index_build.py` 同理。

用户已确认运行以下配对评测，文件须不存在；GPU编号按实际空闲卡选择：

```bash
CUDA_VISIBLE_DEVICES=1 bash baseline/run_index_build.sh \
  --dataset LAION --reference-backend cuda_batched --backends cuda_incremental \
  --batch-size 16384 --cluster-tile 2000 --solve-batch 128 \
  --output V100/index_build_optimization/20260920/LAION_incremental.json
```

新runner记录 `reference_backend`，此处 `state_comparison` 比较对象是旧batched。第一阶段 `draw_index_build_optimization.py` 假定三数据集及reference/compatible/batched齐全，不能直接用于这份双后端LAION结果。使用以下命令生成新旧曲线、历史图方法对照、阈值实测点比较及数据检查：

```bash
/home/lwx/.conda/envs/TCR/bin/python draw/draw_incremental_build.py \
  V100/index_build_optimization/20260920/LAION_incremental.json
```

汇总为同目录 `LAION_INCREMENTAL_REPORT.md`；验证文件明确区分数据/计时检查通过与性能目标达标。原始数据、日志和全部176个搜索点均保留，图只输出PNG。
