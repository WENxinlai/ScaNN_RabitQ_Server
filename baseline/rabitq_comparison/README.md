# 首轮量化构建与质量对照

范围和解释边界见 [PLAN.md](PLAN.md)。四实现：`torch`、`fused`、`cuvs_slow`、`cuvs_fast`；每实现三次fresh量化。通过合成数据正确性门槛后，自动进入T2I百万规模。此轮没有查询QPS或Recall测量。

## 环境与运行

- Python/PyTorch：`/home/lwx/.conda/envs/TCR/bin/python`。
- cuVS适配器：`cuvs_bench_env`的nvcc、头文件和运行库，链接现有`cuvs_rabitq/cpp/build/libivf_rabitq.a`；COMPILE.json保存精确命令和指纹。
- 融合实现来自现有`baseline/index_build_kernels/quantize.py`及`ops.cu`，本任务不改变这些已有实现。LOCK.json记录运行时文件内容；实验期间不要修改被锁定文件。
- 准备与编译（CPU工作）：`python -m baseline.rabitq_comparison.prepare`、`python -m baseline.rabitq_comparison.compile`。请使用上述TCR解释器。
- 后台入口：`python -m baseline.rabitq_comparison.launch`。已有队列运行时不要重复启动；suite使用文件锁阻止重复执行。
- 程序先选择空闲卡，之后始终使用同一GPU UUID。各实现独立进程串行，限定8个可用逻辑CPU核。其他任务占卡时等待；测量中出现其他GPU进程则停止当前实验并保留日志。

## 产物

结果目录：`/home/lwx/V100/rabitq_comparison/20261124_quantization_v1/`。

- `LAUNCH.json`：后台PID；`PROGRESS.json`：当前阶段；`QUEUE.log`：异常调用栈。
- `DATA.json`、`LOCK.json`：输入及源码指纹。缓存中心未声明等于历史P0。
- `CORRECTNESS.json`：四条路径接入全部通过后生成。
- `jobs/`：每次真实计时、分阶段时间、质量审计、显存采样与原始输出指纹。
- `logs/`：每个进程输出与逐时刻NVML记录。审计过程显存不混入正式计时区间的峰值。
- 全部12次完成后生成`SUMMARY.csv`、`REPORT.md`及`QUANTIZATION_COMPARISON.png`。

原始样本编码、旋转矩阵、辅助系数和编译产物位于忽略目录`.cache/rabitq_comparison/20261124_quantization_v1/`，不上传Git。中途失败保留在`attempts/`，应先解决原因，再恢复队列。已完成测量不会被默默覆盖。

SIFT扩展：设置`RABITQ_DATASET=SIFT`后使用同一入口，结果和缓存改为`20261124_quantization_sift_v1/`。具体已确认口径见[SIFT_PROTOCOL.md](SIFT_PROTOCOL.md)。默认仍为T2I；已经完成的T2I实验请直接读取历史产物，旧源码版本保存在提交`731c780`，不在旧目录启动新版队列。

配色重绘：`python draw/draw_quantization_comparison.py --run <结果目录> --dataset T2I`，SIFT使用`--dataset SIFT`。只读取SUMMARY.json，生成`QUANTIZATION_COMPARISON_COLORED.png`及输入哈希审计，保留旧图。灰/蓝/橙/绿分别表示PyTorch/融合CUDA/cuVS逐向量/cuVS公共t；指标解释见[METRICS.md](METRICS.md)。

## 数据解读

方向匹配衡量残差方向量化是否接近；内积误差采用同一10K随机数据库样本与独立query配对、FP64参考。它不代表近邻Recall，也没有运行FP16查询kernel或cuVS的LUT筛选。TCR使用实际存储的FP16校正参数，cuVS使用原生FP32参数；旋转和搜索策略也不同。跨实现结果首先反映原生输出的整体效果，纯并行映射收益需后续控制变量实验。

NVML进程峰值包含上下文及内存池预留，是20ms采样下界。PyTorch allocated/reserved另列；cuVS异步池高水位计数是进程自启动以来的计数，可能包含计时前库预热，不能直接当成与PyTorch相同口径的构建峰值。
