# Cross-template GPU comparison

总体决策见 [总报告](../REPORT.md)。本报告保留该实验的协议与完整核心数据。

## 协议、输入与实现

起始提交 `8916d78cd7dc2f6476dd5e97c59b26d41f36fc18`；全部新增文件位于两个 P1 独立目录。使用 TCR Python / PyTorch 2.6.0+cu124 / V100 sm_70，关闭 TF32 和 FP16 降精度归约。正式 GPU 查询不读取原始 FP32 底库。原始底库只用于编码、精确GT和误差参考。

三个主集沿用原生 cuVS K=2000 分区、未中心化残差二阶矩 PCA、原始ID/零向量映射和固定随机/Top100近邻对。OpenAI、DEEP沿用各自历史分区并补齐同分区 native 误差/存储参考；它们不是三主集的原生 cuVS 分区来源。DEEP native buffer 实际为128D补齐，原始向量为96D，显存按实际 buffer计入。LAION-Text保留历史谱定义，未混入主分配器的二阶矩谱。

计时：同数据集同一张独占V100，正反序交替5轮，每时段2次预热+3次同步 wall-clock；10组均值取中位数/IQR，query级质量与round-direction级速度比各做2000次seed100配对bootstrap。边界为GPU FP32 query到GPU原始Top10 IDs，包含旋转/路由/调度/两阶段/零向量处理，排除建库、JIT、传输。阶段CUDA事件另采，不与wall-clock强行相加。

oracle为锁定的Top3候选、A0/A1/A2选中配置及历史部署/S4/S5配置的并集，不是所有可能CUDA实现的全局最优。正式oracle轮次对已部署形状使用生产特化内核，其他形状使用新通用内核；CPU暂存索引只发生在预热前，计时内完整GPU resident。初轮通用内核oracle保留在 `generic_oracle_reference/`，选型没有回调。

## P1-1 / P1-2：固定主点完整结果

| Dataset | Config / bits | Dimensions | Recall@10 CUDA | Coverage@R | Neighbor RMSE / native | Resident MiB | Query ms [Q25,Q75] | QPS | Quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAION | B2 [9, 7] | [256, 256] | 0.95811 | 0.95986 | 0.817 | 511.21 | 26.352 [26.349,26.355] | 379,481 | FAIL |
| LAION | B3 [10, 8, 7] | [128, 128, 256] | 0.95834 | 0.95983 | 0.789 | 514.99 | 23.383 [23.366,23.389] | 427,661 | PASS |
| COHERE | A1 [16, 8, 4] | [192, 192, 384] | 0.96651 | 0.96751 | 0.521 | 763.43 | 29.636 [29.626,29.650] | 337,428 | PASS |
| COHERE | A2 [16, 8, 4] | [160, 288, 320] | 0.96226 | 0.96302 | 0.458 | 763.43 | 27.084 [27.042,27.096] | 369,223 | FAIL |
| COHERE | B1 [10, 8, 7] | [224, 32, 512] | 0.96817 | 0.96895 | 0.440 | 759.62 | 52.693 [52.674,52.702] | 189,778 | PASS |
| GIST | A1 [16, 8, 4] | [160, 448, 352] | 0.91230 | 0.91310 | 0.421 | 934.00 | 3.100 [3.020,3.354] | 322,557 | PASS |
| GIST | A2 [16, 8, 4] | [128, 576, 256] | 0.90950 | 0.91020 | 0.356 | 949.26 | 2.685 [2.626,2.755] | 372,462 | FAIL |
| GIST | B1 [10, 8, 7] | [224, 32, 704] | 0.91360 | 0.91470 | 0.450 | 922.56 | 5.776 [5.749,6.100] | 173,131 | PASS |

RMSE列采用P0冻结的完整表示FP32内积估计器及FP64平方误差累计；CUDA Recall来自真实查询kernel。mode0复用FP16查询头分数，mode2补偿头部舍入并直接抵消beta，具体模式与数值偏差保存在QUALITY.json，不将离线RMSE称作CUDA全近邻评分实测。质量同时检查码字≤8 bit/dim、常驻字节≤native、Recall损失≤0.20pp、近邻IP RMSE≤native。LAION B2差距只有0.003pp，但门槛不改；其离线结果0.95816达标，CUDA0.95811未达标，两种执行结果分别记录。

| LAION offline | bits | Residual NMSE | Neighbor IP RMSE | Recall@10 |
| --- | --- | --- | --- | --- |
| B2 | [9, 7] | 5.27075733e-05 | 8.56178086e-05 | 0.95816 |
| B3 | [10, 8, 7] | 5.44426054e-05 | 8.26494536e-05 | 0.95834 |
| B4 | [9, 9, 7] | 5.14840948e-05 | 8.61184038e-05 | 0.95815 |

B4仅离线验证，没有QPS。B3/B4同PCA、同边界、同旋转、同scale数量和尾段编码，只改变前两段10/8与9/9位分配。B2/B3头部码字同为288B/vec，尾部同为224B/vec；B3多一个4B scale，仍小于native总显存。

| Offline paired contrast | Recall delta pp | 95% CI pp |
| --- | --- | --- |
| B3_offline_vs_B2_offline | 0.0180 | [-0.007, 0.043] |
| B4_offline_vs_B2_offline | -0.0010 | [-0.029, 0.025] |
| B4_offline_vs_B3_offline | -0.0190 | [-0.041, 0.002] |

| Dataset | CUDA paired contrast | Recall delta pp | 95% CI pp |
| --- | --- | --- | --- |
| LAION | B3_cuda_vs_B2_cuda | 0.0230 | [-0.002, 0.048] |
| COHERE | A2_cuda_vs_A1_cuda | -0.4250 | [-0.476, -0.374] |
| COHERE | B1_cuda_vs_A1_cuda | 0.1660 | [0.133, 0.203] |
| COHERE | B1_cuda_vs_A2_cuda | 0.5910 | [0.532, 0.652] |
| GIST | A2_cuda_vs_A1_cuda | -0.2800 | [-0.41, -0.16] |
| GIST | B1_cuda_vs_A1_cuda | 0.1300 | [0.02, 0.24] |
| GIST | B1_cuda_vs_A2_cuda | 0.4100 | [0.26, 0.57] |

LAION B3−B2 的CUDA Recall差为0.023pp，95% CI [−0.002,0.048]pp，跨越零；本轮没有证明两者Recall存在统计显著差异。保留B3的依据是严格门槛、稳定吞吐优势与显著更低的近邻RMSE的组合。

很小的Recall差异不自动等于统计显著。近邻RMSE的配对区间单列于 `p1_4/RMSE_PAIRED_CI.json`，按query重采样，100个近邻作为同一query内部相关观测保留。

### 同一召回门槛下的已观测最快点

| Dataset | Config | Target | top_c / R | Recall | QPS | Status |
| --- | --- | --- | --- | --- | --- | --- |
| LAION | B2 | 0.95814 | — | — | — | FAIL |
| LAION | B3 | 0.95814 | 32 / 256 | 0.95834 | 427,661 | PASS |
| COHERE | A1 | 0.96517 | 96 / 128 | 0.96651 | 337,428 | PASS |
| COHERE | A2 | 0.96517 | 128 / 128 | 0.97082 | 307,600 | PASS |
| COHERE | B1 | 0.96517 | 96 / 32 | 0.96727 | 208,895 | PASS |
| GIST | A1 | 0.91200 | 64 / 64 | 0.91230 | 322,557 | PASS |
| GIST | A2 | 0.91200 | 96 / 32 | 0.92790 | 357,323 | PASS |
| GIST | B1 | 0.91200 | 64 / 32 | 0.91310 | 182,173 | PASS |

Cohere/GIST网格为13档top_c及已确认R组合，全配置保留，非法top_c×local_k<R点预先过滤。这里只在真实观测点中选最快，不插值。GIST A2主点失败，但扩大top_c并减小R后可达标且更快；这与固定主点的结论并不矛盾。曲线目标用统一锁定门槛，不把不同top_c下的FP16基线当作同预算损失。

| Dataset | Config | Projection ms | L2 routing ms | Scheduling ms | Stage1 ms | Stage2 ms |
| --- | --- | --- | --- | --- | --- | --- |
| LAION | B2 | 0.448 | 2.846 | 0.089 | 14.222 | 8.788 |
| LAION | B3 | 0.447 | 2.841 | 0.089 | 12.159 | 7.853 |
| COHERE | A1 | 0.923 | 3.738 | 0.224 | 19.471 | 5.302 |
| COHERE | A2 | 0.920 | 3.767 | 0.224 | 16.688 | 5.512 |
| COHERE | B1 | 0.988 | 3.741 | 0.224 | 41.105 | 6.693 |
| GIST | A1 | 0.194 | 0.539 | 0.039 | 1.666 | 0.609 |
| GIST | A2 | 0.192 | 0.538 | 0.039 | 1.326 | 0.537 |
| GIST | B1 | 0.194 | 0.539 | 0.039 | 4.323 | 0.679 |

| Dataset | Config | Packed Stage1 ms | Predecoded Stage1 ms | Score max error |
| --- | --- | --- | --- | --- |
| LAION | B2 | 14.196 | 9.446 | 0.00000000 |
| LAION | B3 | 14.259 | 9.444 | 0.00000000 |
| COHERE | B1 | 40.994 | 26.107 | 0.00000000 |
| GIST | B1 | 4.315 | 2.806 | 0.00000000 |

编译资源审计：通用 packed Stage1 在local_k=32/16时分别使用118/78寄存器每线程，均无spill；Stage2使用56寄存器、4KiB静态共享内存。224/32边界按16D tile判断，9-bit tile采用安全的2字节对齐读取。DEEP的local_k=128编译档使用255寄存器并有spill，保留该限制，不宣称无寄存器压力。上述是ptxas编译资源，不是硬件计数器实测。详见CUDA_COMPILER_RESOURCES.json。

预解码对照同时改变HBM表示和解包工作，差值不能解释为可直接相加的“纯解包指令耗时”。另有 `STANDALONE_DECODE.json`，测的是全索引解码并写回全局FP16，不是在线片上解包。LAION通用实现下B2/B3 Stage1接近，生产B3的优势包含固定形状特化；因此本轮不声称三段在任意同等优化内核上必然更快。

| File | Meaning |
| --- | --- |
