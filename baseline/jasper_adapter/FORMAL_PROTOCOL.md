# Jasper 三数据集 GPU 常驻查询评测

2026-10-30，用户已明确同意本文件对应的具体网格。

- SIFT/T2I/LAION 各 1M base，独立 query 前 1000/10000；复用已核验的 FP32 归一化输入与 cosine 精确 GT，k=10。沿用输入哈希，不能使用原始未归一化距离 GT。
- 单张空闲 V100，独立进程按数据集串行；默认 GPU0，运行前再次检查竞争。
- 官方源码 https://github.com/saltsystemslab/Jasper ，固定 commit `a0173f41a0240ff52800b42320fa0132603f9e08`。4-bit RaBitQ + 官方最终 beam 精排；原始图向量存储为 FP16，距离累加 FP32。精度差异通过共同 FP32 GT 反映，精排精确性仅针对 FP16 存储向量。
- 固定 R=64、alpha=1.2、构建 L=64、workspace_budget=10GB、量化 seed=100，官方其余构建默认参数。图保持在 GPU；无插入、删除或 host offload。
- 搜索 beam_width：16/24/32/48/64/96/128/192/256/384/512/768/1024/1536，limit=2×beam。两个 batch 复用同一索引；保存全部原始点，不跨不同索引拼接曲线。
- 每点预热2次，正式3组、每组3次连续完整调用，结束后同步；QPS=batch/三组平均秒数。与现有 ANNS 曲线一致，query 的 FP32→FP16 转换、量化查询准备、动态分配、搜索、候选精排、GPU输出和必要同步全计时。排除共同归一化、文件读取、初始H2D、D2H、GT、JIT与构建。
- 每数据集3次 fresh build，输入FP32 base已在GPU，计入FP16转换、建图/索引布局、RaBitQ量化和同步；报告各次及均值、中位数。索引保存/加载单列；查询使用第3次图。初始化CUDA/cuBLAS等使用小规模预热，费用单列。
- 正确性门槛：小规模128/200/512维输出形状、有效/不重复ID、返回距离独立FP64核对、重复调用一致性、save/load对应关系；高预算检查对精确GT的Recall，同时保留FP16与原FP32排名差异。正式逐点检查ID/分数/Recall，任何失败保留原因，不画入有效曲线。
- GPU进程监测覆盖正式运行；检测到其他进程时标记受干扰，保留失败尝试，选择空闲窗口重测。计时工具不插桩kernel。查询结果存为小型NPZ，数据集和索引文件留本地缓存、不提交。
- 汇总复用 `V100/query_optimization/20261011_routing_transfer/PLOT_SOURCES.json` 的五方法来源，生成新的六方法图，保留旧图。每子图x范围0.85–1，x标签`recall@10`、y标签`QPS`、y对数10的幂次刻度；图例`Ours`/`Jasper`，仅PNG，无faint scatter。
- Hitcher host-to-host曲线与本次GPU常驻图计时不同，继续保留独立图。总体计划中的host-to-host主口径，此轮依用户确认切换为现有ANNS图的GPU常驻口径。

结果根：`V100/similarity_join_analysis/20261030_jasper/`。编译/接入证据：`V100/similarity_join_analysis/20261030_jasper_setup/`。
