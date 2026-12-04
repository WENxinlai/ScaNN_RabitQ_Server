# STPQ：Phase 0 离线可行性验证

设计来源为本目录用户提供的 `stpq_codex_design_spec.md`（请求中称 `DESIGN_SPEC.md`）。
本目录目前只实现离线模型，不编译 STPQ CUDA kernel，不改变生产代码。

## 本轮范围

- SIFT/T2I/LAION 各 1M；独立 query 前 1000/10000，归一化 FP32，精确 cosine GT，k=10。
- 直接加载缓存中心和标签。SIFT/T2I 使用用户指定的 `kmeans_cache_sift.pt`/`kmeans_cache.pt`。
  LAION 使用已有官方 ScaNN CPU AVQ 分区 `.cache/partition_ablation/20261201_cpu_laion_v1/LAION/avq/partition.npz`：这是保存了原坐标系 FP32 中心的完整缓存，非 GPU P0；不将结果解释成分区之间的比较。
- PCA：seed100，从 base 残差抽取 100K，未中心化二阶矩，FP64 特征分解，旋转保存为 FP32；补齐 16 维。
- 规格网格：D1=16/32/48/64/96，alpha=1/.8/.65/.5/.4，Tail=4/2 bit，top_c=32/48/64。
- 查询按 FP32 内积选簇。同簇候选按原始 base ID 顺序，每 tile16，query group32；none/pc1 两种组法。
- 只统计单簇独立 online Top-10，以及固定 tau=.85/.95。**不使用跨簇 top-k 门槛，不使用最终 GT 门槛帮助剪枝。**
- 一个 tile 的所有 pair 用进入该 tile 前的门槛判断，随后才更新该簇 Top-10。每簇重新从 -inf 开始；最终合并各簇局部结果。
- 量化为规格的半整数网格，scale 用 FP16 保存后重建；Head、旋转后的 query、解码 Tail 均舍入 FP16。离线用这些操作数的 FP32 点积，不声称逐位复现未来 WMMA kernel。
- FP16 基线直接对原始归一化向量/查询的 FP16 表示打分；候选集与 STPQ 相同。增加不剪枝量化对照，分辨量化与剪枝损失。
- `delta_recall = baseline_recall - stpq_recall`，门限 .003 为 **0.3 个百分点**。同时保存对基线返回 ID 的保留率。
- 固定 tau：统计 exact-positive pair 的剪枝保留率，以及全库精确 GT 的 query-level duplicate recall/precision；无正例输出空值，不能当作 100% 召回。LAION 为 image base/text query，固定高阈值结果只用于数值诊断。

## 统计与边界

`p_pair` 以真实候选 pair 为分母；`p_cand_union` 以每个 query group 实际扫描的候选为分母；
`p_tile_skip` 以 group×candidate tile 为分母。末尾不满32/16的分组只计有效 query/candidate。
pc1 仅在同簇内按 `q@P[:,0]` 排序，不能跨簇改变候选或依赖未来 top-k。

FP16 有舍入误差。规格中 alpha=1 的柯西界仅对未舍入的 head 和真实 tail 范数成立；
本轮按规格存 FP16 norm，记录 native UB 对精确分数的违反次数，不把 alpha=1 宣称为浮点严格安全。

理论模型按规格输出 `D/(D1+p_pair*D2*gamma)`（gamma=1/4）、
`2D/(2D1+p_cand_union*tail_bits*D2/8+4)`。
这些是扫描算术量/逻辑数据加载的乐观模型，排除了 PCA、query 旋转、top-k、同步、稀疏调度和内存事务损耗；gamma4 是假设情形，仍非实际 QPS 保证。
额外输出相对原生 D 维 FP16 的 HBM 比例，防止 T2I pad208 带来基线膨胀。

## 选择和门控

对每个 dataset/batch/top_c 的 local_topk 配置，先限制 delta_recall<=.003，再按 gamma1 FLOPs 缩减、HBM 缩减排序。
全网格原始数据均保存；选择属于本轮探索，未做独立校准/留出验证。
Go 要求 T2I 和 LAION 的 10K-query local_topk 至少各有一个配置同时满足
delta<=.003、p_pair<.15、gamma1 FLOPs>=2.2；1K-query 与各 top_c 单独报告。
阈值模式再高的剪枝率也不能替代 Top-K 门控。无达标组合明确报 No-Go。

## 运行

```bash
CUDA_VISIBLE_DEVICES=4 /home/lwx/.conda/envs/TCR/bin/python baseline/stpq/offline_feasibility.py --self-test
CUDA_VISIBLE_DEVICES=4 /home/lwx/.conda/envs/TCR/bin/python baseline/stpq/offline_feasibility.py --dataset sift
# 同一进程队列串行执行 t2i、laion；完整命令、hash 和进度写入结果目录。
```

结果目录：`V100/stpq/phase0_feasibility/`。脚本只记录离线评估运行时间，不测 QPS、构建速度或实际 HBM 流量。

2026-12-04 用户追加授权分卡并行：SIFT 原进程继续使用 GPU4，T2I 使用 GPU5，LAION 使用 GPU6。
`run_phase0_parallel.py` 接管现有 SIFT worker，并启动另外两个独立进程；旧串行队列父进程已终止，SIFT 未重启。
新增 `--no-report` 只控制共享汇总文件的写入，评估算法与参数网格不变。新 worker 各自写数据集目录，
全部退出后由 supervisor 统一汇总；`QUEUE.json` 保存 PID、GPU、进度及失败状态。Phase 1/2 不会自动启动。

## 解耦两阶段离线验证（2026-12-04）

原块内剪枝 Phase 0 已完成且 NO-GO。后续用户明确授权另一条离线路径：
先用 FP16 Head 取得每条 query 的全局 Top-R，再以 group-wise 4-bit Tail 精排。
协议见 [DECOUPLED_PROTOCOL.md](DECOUPLED_PROTOCOL.md)，入口 `decoupled_feasibility.py`；
`run_decoupled.py` 负责分卡后台调度，`analyze_decoupled.py` 校验并汇总完整结果。
`test_decoupled.py` 为独立小规模正确性检查，`audit_decoupled_baseline.py` 用于解释矩阵分块舍入差异。

三数据集完整792配置已完成，指定质量/维度门槛下无达标配置。
报告：`V100/stpq/decoupled_feasibility/INTERPRETATION.md`；完整数据：同目录 `ALL_POINTS.csv`。
该路径也只做离线验证，尚未实现 CUDA kernel，不修改原生产链路。

## Decoupled-STPQ CUDA v1（2026-12-04，已完成）

后续8-bit尾码v2通过离线质量门槛后，用户授权了独立CUDA实现与实测。
协议：[CUDA_V1_PROTOCOL.md](CUDA_V1_PROTOCOL.md)；结果：
[REPORT.md](../../V100/stpq/cuda_v1/REPORT.md)。原STPQ块内剪枝方案仍为NO-GO，未实现`stpq_v1.cu`。

- `build_decoupled.py`：复用固定分区，生成残差PCA、FP16 head、group32 int8 tail和按簇布局。
- `decoupled_stage1.cu`：64线程/32条query、WMMA短维评分、LOCAL_K=16/32/R。
- `tail8_rerank.cu`：每query四warp精排全局R个候选；`decoupled.py`连接GPU路由、归并与精排。
- `baselines_cuda.py`：同分区FP16/RaBitQ对照；两个`*_960.cu`为GIST维度扩展。
- `rabitq_quantization.py/.cu`：原融合量化器的隔离副本，不依赖其他未提交开发改动。
- `test_cuda_decoupled.py`：小规模参考检查；`audit_cuda_v1.py`：全库候选基线审计与反序复测。
- `analyze_cuda_v1.py`：从保存数据生成PNG/CSV/报告；`final_audit_cuda_v1.py`：完整性、质量和源码审计。

复现（GPU编号应先检查空闲情况；正式重跑将更新该结果目录，归档旧结果后执行）：

```bash
export PATH=/home/lwx/.conda/envs/TCR/bin:$PATH
export CUDA_VISIBLE_DEVICES=4 TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2
python baseline/stpq/test_cuda_decoupled.py
python baseline/stpq/bench_decoupled.py --dataset SIFT
python baseline/stpq/bench_decoupled.py --dataset GIST
python baseline/stpq/bench_decoupled.py --dataset LAION
python baseline/stpq/analyze_cuda_v1.py
```

固定目标Recall下，STPQ/FP16吞吐比：SIFT1000/10000为0.753×/0.713×，GIST1000为7.188×，
LAION同模态448为1.472×。GIST使用新960维基线扩展，尚未专门调优；LAION最快达标点使用local32及更多候选簇。
完整LOCAL_K=R质量对照复现v2；local16/32存在额外候选截断损失，详见报告。三种根目录生产文件均保持任务开始时的hash。
