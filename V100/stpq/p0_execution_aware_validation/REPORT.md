# STPQ P0：执行感知分配与Stage-1质量验证

## Executive Summary

1. **[8,8]暂不能替代当前模板**：同256D粗排下Recall=.95741、RMSE/cuVS=1.076，双门槛均失败。
2. **同边界[8,8,8]对照确认混合位宽有质量收益**：[10,8,7] Recall提升.096pp，配对95%CI [.066975,.129]pp；Stage1覆盖几乎不变，主要来自精排。
3. **[9,7]有竞争力**：Recall=.95816、RMSE/cuVS=.817、511.208MiB，均达标；但召回余量只有.002pp。与[10,8,7]差值CI含0，不能宣称三段显著优于该两段方案。
4. **硬件约束修复LAION自动选型**：S4自动得到128/128/256；S0三个历史结果及预期S4候选数全部复现。
5. **可执行不等于粗筛质量合格**：Cohere/GIST的S5理论最优A头部只有160/128D；完整重构失真目标未约束Top-R候选丢失。固定表示的宽度消融分别损失.509/.45pp，提示需独立粗筛约束，不能将这些宽度结果冒充不同切分的实测结果。
6. **本轮E1优于E2**：真实STPQ跨集达标AUC为1.000对.9375；原η=.70三集选择的宽度均失败。
7. **仍没有可靠泛化阈值**：.76/.77在当前三集通过，但E1的留一验证2/3通过，GIST失败；PCA诊断LAION≤256D无达标点。
8. **下一轮优先验证[9,7]，保留[10,8,7]正式基线**；Cohere/GIST保留192/160D当前配置，较宽点仅作成本—精度对照。所有成本均为离线proxy，无新QPS结论。

## 实验协议与复现

起始commit `646b19d999b900fd0da6420c53983fc29c31b0d5`，分支main。全局锁SHA256 `dc25f08299da2f76ede0406d01fb342dfb6baee496412b55de4df7b7dae6e29f`，锁定时间Unix 1797584352.0767705，读取query/GT数组发生在锁定之后。Python3.10.20、PyTorch2.6.0+cu124、CUDA12.4、V100-SXM2-32GB；关闭TF32与FP16降精度归约，worker各4CPU线程。P0-1与P0-3自动分配两张空闲V100、CPU分配器独立执行，PID/UUID/时间/失败尝试见launches、logs与AUDIT.json。

LAION990448×512 / Cohere1000000×768 / GIST1000000×960（GIST10零底库行不编码）。固定cuVS K2000原生分区、PCA、非零映射、L2路由与Top100误差pairs；完整10K/10K/1K查询。预算32/256/32、96/128/32、64/64/16。seed100、冻结分段QR、41档截断+FP32 LS scale、实际紧凑码字解包、FP16粗筛输入+FP32累加，两份FP16偏置共4B/vec。原FP32底库只用于编码和精确误差真值，不参与正式候选排序/精排。

Full FP16原始离线参考=.96014/.96717/.91400；展示值与精确归档差异明确保留。理论谱为未中心化二阶矩，固定PCA和分区不重新训练。FP16理论失真0只是代理模型假设；误差计算与FP16诊断均保留真实舍入。完整输入路径及文件/数组SHA、源码SHA见AUDIT.json及各INPUTS.json/FILE_ACCESS_AUDIT.json。

## P0-1 核心结果

| Config | Bits | Dims | Resident MiB | Neighbor IP RMSE | RMSE / cuVS | Coverage@R | Recall@10 | Loss pp | Recall pass | RMSE pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | [8, 8] | [256, 256] | 511.208 | 0.000112765 | 1.07625 | 0.95986 | 0.95741 | 0.273 | FAIL | FAIL |
| B1 | [8, 8, 8] | [128, 128, 256] | 514.987 | 0.000114501 | 1.09282 | 0.95982 | 0.95738 | 0.276 | FAIL | FAIL |
| B2 | [9, 7] | [256, 256] | 511.208 | 8.56178e-05 | 0.81715 | 0.95986 | 0.95816 | 0.198 | PASS | PASS |
| B3 | [10, 8, 7] | [128, 128, 256] | 514.987 | 8.26495e-05 | 0.78882 | 0.95983 | 0.95834 | 0.18 | PASS | PASS |

详细字节、NMSE、统计CI、阈值诊断与归档来源见 [P0-1报告](uniform_study/REPORT.md)。

## P0-2 核心结果

| Dataset | Rule | Mode | Dims | Stage1 D | Theory distortion | Deployment |
| --- | --- | --- | --- | --- | --- | --- |
| LAION | S0 | B | [32, 448, 32] | 480 | 1.26071e-05 | — |
| LAION | S4 | B | [128, 128, 256] | 256 | 1.88728e-05 | DEPLOYABLE_NOW |
| LAION | S5 | B | [128, 128, 256] | 256 | 1.88728e-05 | DEPLOYABLE_NOW |
| COHERE | S0 | B | [224, 128, 416] | 352 | 2.9748e-06 | — |
| COHERE | S4 | B | [224, 32, 512] | 256 | 5.34725e-06 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S5 | A | [160, 288, 320] | 160 | 2.89082e-05 | DEPLOYABLE_NOW |
| GIST | S0 | B | [224, 320, 416] | 544 | 1.89945e-06 | — |
| GIST | S4 | B | [224, 32, 704] | 256 | 3.85504e-06 | REQUIRES_KERNEL_EXTENSION |
| GIST | S5 | A | [128, 576, 256] | 128 | 1.50485e-05 | DEPLOYABLE_NOW |

S4跨模式选型不是按数据集硬编码；S5剔除了当前不能直接运行的Cohere/GIST Mode B。S4 A/B逐模式最优及完整11模板枚举/整数下界见 [分配器报告](constrained_allocator/REPORT.md)。新选型不反向读取查询质量。

## P0-3 核心结果

| Experiment | Dataset | Status | Minimum h | E1 | E2 | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| PCA | LAION | INFEASIBLE | — | — | — | — |
| PCA | COHERE | PASS | 192 | 0.791678 | 0.942865 | 0.9657 |
| PCA | GIST | PASS | 160 | 0.799939 | 0.984313 | 0.9124 |
| STPQ | LAION | PASS | 256 | 0.774866 | 0.944913 | 0.95834 |
| STPQ | COHERE | PASS | 192 | 0.791678 | 0.942865 | 0.96651 |
| STPQ | GIST | PASS | 160 | 0.799939 | 0.984313 | 0.9123 |

| Experiment | Predictor | AUC |
| --- | --- | --- |
| PCA | stage1_dim_ratio | 0.571429 |
| PCA | E1 | 1 |
| PCA | E2 | 0.948052 |
| PCA | actual_projected_energy | 1 |
| PCA | stage1_neighbor_IP_RMSE | 0.922078 |
| STPQ | stage1_dim_ratio | 0.675 |
| STPQ | E1 | 1 |
| STPQ | E2 | 0.9375 |
| STPQ | actual_projected_energy | 1 |
| STPQ | stage1_neighbor_IP_RMSE | 0.85 |

宽度全表、旋转子空间投影值、阈值扫描、LODO、置信区间与损失分解见 [宽度报告](width_sensitivity/REPORT.md)。额外维度是逻辑成本proxy，未换算成吞吐。

## 验收汇总

| Requirement | Target | Observed | Status |
| --- | --- | --- | --- |
| 40 formal quality points complete | 40 | 40 | PASS |
| S0 reproduction / 4,7,8,10-bit exact calibration | exact | exact | PASS |
| S4 expected counts and optima | {'LAION': {'A': [0, None], 'B': [8, [128, 128, 256]]}, 'COHERE': {'A': [18, [160, 288, 320]], 'B': [22, [224, 32, 512]]}, 'GIST': {'A': [60, [128, 576, 256]], 'B': [25, [224, 32, 704]]}} | [{'dataset': 'LAION', 'mode': 'A', 'count': 0, 'dims': None, 'status': 'PASS'}, {'dataset': 'LAION', 'mode': 'B', 'count': 8, 'dims': [128, 128, 256], 'status': 'PASS'}, {'dataset': 'COHERE', 'mode': 'A', 'count': 18, 'dims': [160, 288, 320], 'status': 'PASS'}, {'dataset': 'COHERE', 'mode': 'B', 'count': 22, 'dims': [224, 32, 512], 'status': 'PASS'}, {'dataset': 'GIST', 'mode': 'A', 'count': 60, 'dims': [128, 576, 256], 'status': 'PASS'}, {'dataset': 'GIST', 'mode': 'B', 'count': 25, 'dims': [224, 32, 704], 'status': 'PASS'}] | PASS |
| Frozen historical Recall differences <=0.01pp | 0.01 | 1.11022e-14 | PASS |
| All formal packed representations <=8bit and resident cap | PASS | PASS | PASS |
| Uniform8 B0/B1 Recall and RMSE target | both pass | both fail both criteria | FAIL |
| Mixed B2/B3 Recall and RMSE target | both pass | both pass | PASS |
| PCA diagnostic LAION <=0.20pp | 0.2 | 0.413 | FAIL |
| STPQ E1 leave-one-dataset-out selects passing widths for all datasets | 3 | 2 | FAIL |
| Historical files unchanged / own GPU allocations released | PASS | PASS | PASS |
| Production QPS | out of scope | not measured | NOT_APPLICABLE |

执行层全部完成；方法失败保留：Uniform8两点、PCA LAION所有已测宽度、低宽度点、部分阈值/LODO预测，以及全部不可行形状。启动阶段曾遇NumPy bool JSON序列化错误，已修复新增公共写入器并保留失败日志；未改变候选/seed/预算。GPU驱动约274MiB空闲保留量导致初始调度等待，后以无进程+≤512MiB识别空闲；没有终止外部任务。历史文件哈希保护检查通过。

## 下一阶段GPU实验推荐

| Dataset | Config | Stage1 D | Resident MiB | Recall | RMSE | Code B/vec proxy | Kernel | Proxy Pareto | Recommendation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAION | B0 | 256 | 511.208 | 0.95741 | 0.000112765 | 256 | REQUIRES_KERNEL_EXTENSION | PASS | retain_ablation |
| LAION | B1 | 256 | 514.987 | 0.95738 | 0.000114501 | 256 | REQUIRES_KERNEL_EXTENSION | PASS | retain_ablation |
| LAION | B2 | 256 | 511.208 | 0.95816 | 8.56178e-05 | 288 | REQUIRES_KERNEL_EXTENSION | PASS | candidate |
| LAION | B3 | 256 | 514.987 | 0.95834 | 8.26495e-05 | 288 | DEPLOYABLE_NOW | PASS | candidate |
| LAION | frozen_256 | 256 | 514.987 | 0.95834 | 8.26495e-05 | 288 | DEPLOYABLE_NOW | PASS | candidate |
| COHERE | frozen_192 | 192 | 763.435 | 0.96651 | 2.96709e-05 | 384 | DEPLOYABLE_NOW | PASS | candidate |
| COHERE | frozen_224 | 224 | 763.435 | 0.96731 | 2.96631e-05 | 416 | REQUIRES_KERNEL_EXTENSION | PASS | candidate |
| COHERE | frozen_256 | 256 | 763.435 | 0.96784 | 2.9657e-05 | 448 | REQUIRES_KERNEL_EXTENSION | PASS | candidate |
| GIST | frozen_160 | 160 | 934.003 | 0.9123 | 1.58671e-05 | 320 | DEPLOYABLE_NOW | PASS | candidate |
| GIST | frozen_192 | 192 | 934.003 | 0.9126 | 1.5867e-05 | 352 | REQUIRES_KERNEL_EXTENSION | PASS | candidate |
| GIST | frozen_224 | 224 | 934.003 | 0.9128 | 1.58665e-05 | 384 | REQUIRES_KERNEL_EXTENSION | PASS | candidate |
| GIST | frozen_256 | 256 | 934.003 | 0.9129 | 1.58662e-05 | 416 | REQUIRES_KERNEL_EXTENSION | PASS | candidate |

[9,7]需要新的9-bit头部解包及256/256两段边界；Uniform8需要相应执行边界，但本轮检索质量不合格，只保留独立消融。[10,8,7]保留正式模板更稳妥，不过理由应为已验证的质量/部署折衷，不能宣称位宽理论唯一最优。Cohere/GIST增加粗筛宽度会进入量化中段，需要新解包与Stage2补偿边界；禁止将其标为现有FP16头kernel直接可用。本轮没有开发这些kernel或测QPS。

## 图表路径

- [FIG1_UNIFORM_MIXED PNG](figures/FIG1_UNIFORM_MIXED.png) / [PDF](figures/FIG1_UNIFORM_MIXED.pdf)
- [FIG2_WIDTH_PCA PNG](figures/FIG2_WIDTH_PCA.png) / [PDF](figures/FIG2_WIDTH_PCA.pdf)
- [FIG2_WIDTH_STPQ PNG](figures/FIG2_WIDTH_STPQ.png) / [PDF](figures/FIG2_WIDTH_STPQ.pdf)
- [FIG3_SPECTRAL_PCA PNG](figures/FIG3_SPECTRAL_PCA.png) / [PDF](figures/FIG3_SPECTRAL_PCA.pdf)
- [FIG3_SPECTRAL_STPQ PNG](figures/FIG3_SPECTRAL_STPQ.png) / [PDF](figures/FIG3_SPECTRAL_STPQ.pdf)
- [FIG4_ALLOCATION_CONSTRAINTS PNG](figures/FIG4_ALLOCATION_CONSTRAINTS.png) / [PDF](figures/FIG4_ALLOCATION_CONSTRAINTS.pdf)
- [FIG5_LOSS_PCA PNG](figures/FIG5_LOSS_PCA.png) / [PDF](figures/FIG5_LOSS_PCA.pdf)
- [FIG5_LOSS_STPQ PNG](figures/FIG5_LOSS_STPQ.png) / [PDF](figures/FIG5_LOSS_STPQ.pdf)

本次按用户明确要求同时输出PDF矢量与高分辨率PNG，覆盖旧PNG-only默认约定。图2/3/5将PCA诊断与真实STPQ分别成图，不平滑、不插值、不虚构QPS。所有实验代码/结果都在本轮独立目录，未修改生产kernel、历史报告或论文。
