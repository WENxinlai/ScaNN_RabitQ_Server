# STPQ P1：模板部署、跨模板对照与 base-only 分配器验证

## 核心结论

1. **保留当前 LAION [10,8,7]。** 相比新实现的两段 [9,7]，当前生产特化实现快 1.127×（配对95% CI [1.127, 1.128]），Recall 0.95834 对 0.95811。后者略低于0.95814门槛，不能按显示值四舍五入判通过。
2. **保留 Mode A / Mode B 双模板作为已验证的部署选择。** Cohere/GIST 的 Mode B 已实际扩展并运行，精度达标；Mode A 在达到同一召回目标时吞吐更高。因此结论不是由“Mode B 缺少 kernel”造成。
3. **三段的价值是当前数据上的误差分配与可部署组合，不是段数越多必然越快。** 同边界 B4 [9,9,7] 的重构 NMSE 更低，但近邻 IP RMSE 和 Recall 弱于 [10,8,7]。两段/三段的吞吐差包含特化程度、9-bit 解包对齐和实现差异。
4. **A3 默认512伪查询：正式质量通过 3/5，质量与95% oracle性能目标同时通过 2/5。** 未通过点与无候选点完整保留；LAION-Text仅谱分析，不计入分母。不能据此宣称已经获得普遍可靠的自动分配器。
5. **预先锁定的 LODO 规则正式质量通过 1/5。** 128/512/2048及三个seed的结果表明，更多伪查询或更多候选不保证最终测试质量提高。不能在本轮测试结果上改阈值后再称独立验证。
6. **下一步建议：保留已验证主点，A3继续作为候选生成/诊断工具。** 需要独立的 base 校准验证划分、质量置信下界与更保守的候选覆盖约束；这些是下一轮假设，本轮未修改锁定规则。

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

## P1-3：自动分配器与独立泛化

A0在相同显存、8-bit及执行形状空间内最小化理论失真；A1额外E1≥.70；A2额外E1≥.76/.77。A3按五个E1阈值及相邻宽度筛选，每模板/宽度保留Top3，另有Top1消融。选择仅用base伪查询，排除自身后精确Top100；默认512，嵌套128/2048，seed42/100/2026。每个候选编码后复用到全部规模/seed，GT和native参考也复用。

| Dataset | Allocator | Selected | Recall | RMSE | QPS | Quality | QPS / oracle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LAION | A3_Top3 | 224b9_288b7 | 0.95420 | 9.295e-05 | 396,050 | FAIL | — |
| LAION | A3_Top1 | 224b9_288b7 | 0.95420 | 9.295e-05 | 396,050 | FAIL | — |
| LAION | A0 | 256b9_256b7 | 0.95811 | 8.562e-05 | 378,835 | FAIL | — |
| LAION | A1 | 256b9_256b7 | 0.95811 | 8.562e-05 | 378,835 | FAIL | — |
| LAION | A2_076 | 256b9_256b7 | 0.95811 | 8.562e-05 | 378,835 | FAIL | — |
| LAION | A2_077 | 256b9_256b7 | 0.95811 | 8.562e-05 | 378,835 | FAIL | — |
| COHERE | A3_Top3 | 192b16_192b8_384b4 | 0.96651 | 2.967e-05 | 337,784 | PASS | 1.000 |
| COHERE | A3_Top1 | 192b16_192b8_384b4 | 0.96651 | 2.967e-05 | 337,784 | PASS | 1.000 |
| COHERE | A0 | 224b10_32b8_512b7 | 0.96817 | 2.507e-05 | 190,190 | PASS | 0.563 |
| COHERE | A1 | 224b10_32b8_512b7 | 0.96817 | 2.507e-05 | 190,190 | PASS | 0.563 |
| COHERE | A2_076 | 224b10_32b8_512b7 | 0.96817 | 2.507e-05 | 190,190 | PASS | 0.563 |
| COHERE | A2_077 | 224b10_32b8_512b7 | 0.96817 | 2.507e-05 | 190,190 | PASS | 0.563 |
| GIST | A3_Top3 | 192b16_384b8_384b4 | 0.91230 | 1.678e-05 | 301,955 | PASS | 0.913 |
| GIST | A3_Top1 | 192b16_384b8_384b4 | 0.91230 | 1.678e-05 | 301,955 | PASS | 0.913 |
| GIST | A0 | 224b10_32b8_704b7 | 0.91360 | 1.697e-05 | 173,877 | PASS | 0.525 |
| GIST | A1 | 224b10_32b8_704b7 | 0.91360 | 1.697e-05 | 173,877 | PASS | 0.525 |
| GIST | A2_076 | 224b10_32b8_704b7 | 0.91360 | 1.697e-05 | 173,877 | PASS | 0.525 |
| GIST | A2_077 | 224b10_32b8_704b7 | 0.91360 | 1.697e-05 | 173,877 | PASS | 0.525 |
| OPENAI | A3_Top3 | 256b16_768b8_512b4 | 0.97540 | 1.618e-05 | 317,958 | PASS | 1.000 |
| OPENAI | A3_Top1 | 256b16_768b8_512b4 | 0.97540 | 1.618e-05 | 317,958 | PASS | 1.000 |
| OPENAI | A0 | 32b16_1440b8_64b4 | 0.47284 | 2.397e-05 | 461,442 | FAIL | — |
| OPENAI | A1 | 224b10_32b8_1280b7 | 0.97501 | 2.214e-05 | 219,592 | PASS | 0.691 |
| OPENAI | A2_076 | INFEASIBLE | — | — | — | FAIL | — |
| OPENAI | A2_077 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A3_Top3 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A3_Top1 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A0 | 32b9_64b7 | 0.81884 | 3.091e-04 | 133,740 | FAIL | — |
| DEEP | A1 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A2_076 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A2_077 | INFEASIBLE | — | — | — | FAIL | — |

失败质量点的QPS regret不定义为有效部署性能目标，表中留空；其真实QPS仍保留。候选生成召回定义为“oracle中正式质量达标点被Top3池覆盖的比例”，并另列是否包含最快达标oracle。此oracle范围有限，不能外推为全局最优。

| Dataset | Top3 count | Oracle count | Candidate-generation recall | Fastest oracle in pool |
| --- | --- | --- | --- | --- |
| LAION | 16 | 16 | 1.000 | True |
| COHERE | 32 | 32 | 1.000 | True |
| GIST | 39 | 40 | 0.929 | True |
| OPENAI | 28 | 29 | 1.000 | True |
| DEEP | 0 | 1 | — | False |

| LODO held-out | Pseudo count from other base datasets | Selected | Test Recall | Quality |
| --- | --- | --- | --- | --- |
| LAION | 512 | 224b9_288b7 | 0.95420 | FAIL |
| COHERE | 128 | 192b16_192b8_384b4 | 0.96651 | PASS |
| GIST | 128 | 160b16_416b8_384b4 | 0.91180 | FAIL |
| OPENAI | 2048 | INFEASIBLE | — | FAIL |
| DEEP | 128 | INFEASIBLE | — | FAIL |

LODO的样本规模选择规则在初始协议预注册；独立CPU进程只读取五个base校准SELECTION_LOCK，文件访问清单见 `LODO_LOCK.json`。允许留出集自身base正常建库校准，禁止正式query/GT参与参数选择。不能把这组有限数据集上的探索性验证当作已经证明的跨域泛化定理。

| Dataset | 512-query seed selections (100/42/2026) | Unique choices | Formal Recall range |
| --- | --- | --- | --- |
| LAION | ['224b9_288b7', '64b10_192b8_256b7', '128b10_128b8_256b7'] | 3 | 0.95420–0.95834 |
| COHERE | ['192b16_192b8_384b4', '192b16_192b8_384b4', '192b16_192b8_384b4'] | 1 | 0.96651–0.96651 |
| GIST | ['192b16_384b8_384b4', '192b16_384b8_384b4', '160b16_416b8_384b4'] | 2 | 0.91180–0.91230 |
| OPENAI | ['256b16_768b8_512b4', '256b16_768b8_512b4', None] | 2 | 0.97540–0.97540 |
| DEEP | [None, None, None] | 1 | —–— |

LAION的伪查询可行配置在正式测试上仍可能失败，说明必要Coverage约束和小样本base质量通过并非正式质量的充分条件。多候选择优还会增加选择噪声；本轮保留Top3与Top1的全部差异，没有利用测试集重新筛池。

### 校准成本

| Dataset | Generator | Candidates | Pseudo GT s | Encoding s | Quality s | GPU timing s | Torch peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LAION | Top3 | 16 | 0.98 | 98.96 | 8.26 | 16.89 | 5504.1 |
| LAION | Top1 | 8 | 0.98 | 47.32 | 3.99 | 8.42 | 5504.1 |
| COHERE | Top3 | 32 | 1.03 | 247.49 | 15.12 | 38.79 | 8282.4 |
| COHERE | Top1 | 14 | 1.03 | 108.39 | 6.51 | 17.49 | 8282.4 |
| GIST | Top3 | 39 | 1.40 | 365.20 | 19.07 | 32.23 | 10326.7 |
| GIST | Top1 | 18 | 1.40 | 171.66 | 8.80 | 15.05 | 10326.7 |
| OPENAI | Top3 | 28 | 1.42 | 398.07 | 14.03 | 33.76 | 16465.3 |
| OPENAI | Top1 | 12 | 1.42 | 171.84 | 6.03 | 14.90 | 16465.3 |
| DEEP | Top3 | 0 | 0.67 | 0.00 | 0.00 | 0.00 | 0.0 |
| DEEP | Top1 | 0 | 0.67 | 0.00 | 0.00 | 0.00 | 0.0 |

这里量化编码复用冻结PCA，不是重新拟合PCA的fresh建库基准。Top1成本是同一运行已复用子集的阶段工作量求和，不是单独重跑wall-clock。`native_build_s`原始字段包含Context加载/哈希/PCA准备及native构建，应解释为context/native setup；总worker时间还含native误差参考、布局、记录等。峰值包括FP32底库及构建工作区，不等于常驻索引；NVML100ms采样与Torch active峰值均存档。不能把此峰值当作索引大小。DEEP的A3候选池为空，其共享GT/FP16/native参考仍为A0/oracle对照生成，不应当作A3部署时不可避免的开销。

| Dataset | Generator | Single cached-PCA build s | Attributed validation s | Extra fraction | NVML peak MiB |
| --- | --- | --- | --- | --- | --- |
| LAION | Top3 | 5.44 | 135.88 | 0.960 | 6858.0 |
| LAION | Top1 | 5.44 | 71.50 | 0.924 | 6858.0 |
| COHERE | Top3 | 6.01 | 318.01 | 0.981 | 10030.0 |
| COHERE | Top1 | 6.01 | 149.00 | 0.960 | 10030.0 |
| GIST | Top3 | 7.65 | 437.53 | 0.983 | 12522.0 |
| GIST | Top1 | 7.65 | 216.54 | 0.965 | 12522.0 |
| OPENAI | Top3 | 12.22 | 472.87 | 0.974 | 19792.0 |
| OPENAI | Top1 | 12.22 | 219.77 | 0.944 | 19792.0 |
| DEEP | Top3 | — | 4.64 | — | 1714.0 |
| DEEP | Top1 | — | 4.64 | — | 1714.0 |

上述额外比例以本轮固定PCA下单个入选表示的构建为参照，校准工作包括全部锁定规模/seed敏感性验证；不是生产环境默认512条校准的最小成本，也不是fresh PCA全准备时间的占比。

## P1-4：混合位宽、旋转与偏置

| Bits | Rotation | Both bias | Theory / Uniform8 | Residual NMSE | Neighbor IP RMSE | Coverage | Recall | Fixed-C3 replay |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [10, 8, 7] | True | True | 1.153 | 5.444261e-05 | 8.264945e-05 | 0.95983 | 0.95834 | 0.95834 |
| [10, 8, 7] | True | False | 1.153 | 5.444261e-05 | 1.158209e-04 | 0.95747 | 0.95492 | 0.95718 |
| [8, 8, 8] | True | True | 1.000 | 4.312820e-05 | 1.145014e-04 | 0.95982 | 0.95738 | 0.95739 |
| [8, 8, 8] | True | False | 1.000 | 4.312820e-05 | 1.867047e-04 | 0.95746 | 0.95246 | 0.95469 |
| [10, 8, 7] | False | True | 1.153 | 6.603286e-05 | 9.173771e-05 | 0.95986 | 0.95801 | 0.95798 |
| [10, 8, 7] | False | False | 1.153 | 6.603286e-05 | 1.312449e-04 | 0.95749 | 0.95443 | 0.95667 |
| [8, 8, 8] | False | True | 1.000 | 6.093247e-05 | 1.480621e-04 | 0.95986 | 0.95665 | 0.95662 |
| [8, 8, 8] | False | False | 1.000 | 6.093247e-05 | 2.506988e-04 | 0.95752 | 0.95148 | 0.95363 |

完整16点含只开一个偏置的结果保留在原始CSV。由于beta_delta=FP16(beta_total−beta_head)，只保留其中一个会破坏成对抵消；其大幅退化不能单独解释为“Stage1贡献”。补充 `STAGE_ISOLATED_BIAS.csv` 在改变粗筛beta时保持最终完整偏置不变，且固定C3候选重放排除候选变化。

| Bits | Rotation | Stage1 beta | Complete final beta | Coverage | Recall | Fixed replay |
| --- | --- | --- | --- | --- | --- | --- |
| [10, 8, 7] | True | True | True | 0.95983 | 0.95834 | 0.95834 |
| [10, 8, 7] | True | True | False | 0.95983 | 0.95718 | 0.95718 |
| [10, 8, 7] | True | False | True | 0.95747 | 0.95603 | 0.95834 |
| [10, 8, 7] | True | False | False | 0.95747 | 0.95492 | 0.95718 |
| [8, 8, 8] | True | True | True | 0.95982 | 0.95738 | 0.95739 |
| [8, 8, 8] | True | True | False | 0.95982 | 0.95468 | 0.95469 |
| [8, 8, 8] | True | False | True | 0.95746 | 0.95508 | 0.95739 |
| [8, 8, 8] | True | False | False | 0.95746 | 0.95246 | 0.95469 |
| [10, 8, 7] | False | True | True | 0.95986 | 0.95801 | 0.95798 |
| [10, 8, 7] | False | True | False | 0.95986 | 0.95670 | 0.95667 |
| [10, 8, 7] | False | False | True | 0.95749 | 0.95569 | 0.95798 |
| [10, 8, 7] | False | False | False | 0.95749 | 0.95443 | 0.95667 |
| [8, 8, 8] | False | True | True | 0.95986 | 0.95665 | 0.95662 |
| [8, 8, 8] | False | True | False | 0.95986 | 0.95366 | 0.95363 |
| [8, 8, 8] | False | False | True | 0.95752 | 0.95437 | 0.95662 |
| [8, 8, 8] | False | False | False | 0.95752 | 0.95148 | 0.95363 |

令重构误差 e=r_hat−r。忽略偏置舍入时，不补偿的IP误差为〈q,e〉，完整中心补偿后为〈q−c,e〉；因此即使残差NMSE更大，近邻方向上的投影误差仍可能更小。此代数关系不表示LS scale普遍无偏。重构NMSE按残差空间各方向平方误差计量；近邻IP误差取决于查询方向及中心补偿后的误差投影。两者目标不同，不能由较低NMSE推导更高Recall。固定候选重放与同边界B3/B4支持具体误差分配的作用，但不支持“任意三段都优于任意两段”的结论。

## 验收、推荐与证据边界

| Experiment | Execution | Method quality / performance | Decision |
| --- | --- | --- | --- |
| P1-1 | PASS | B3 PASS; B2 CUDA quality FAIL; B4 offline-only | Keep current B3 |
| P1-2 | PASS | A1/B1 main PASS; A2 main FAIL; all six have passing curve points | Keep dual templates; distinguish fixed-budget and matched-target results |
| P1-3 | PASS | A3 default quality 3/5; performance 2/5; spectral-only LAION-Text N/A | No universal allocator claim |
| P1-4 | PASS | Attribution evidence with paired CIs; partial-bias cancellation caveat | Report score-target mismatch, not universal theorem |

运行中的DEEP native padding适配和oracle结果行字段错误均已修复，失败日志未删除；生产分派oracle纠正保留前一轮通用实现对照。详见 `RECOVERY_LOG.json`。本轮没有更改任何冻结kernel、历史结果或论文文件，最终保护哈希与Git检查见 `AUDIT.json`。

| Dataset | Config | top_c/R/local_k | Recall | QPS | Recommendation |
| --- | --- | --- | --- | --- | --- |
| LAION | B3 | 32/256/32 | 0.95834 | 427,661 | Keep deployed baseline |
| COHERE | A1 | 96/128/32 | 0.96651 | 337,428 | Keep deployed baseline |
| COHERE | A2 | 128/128/32 | 0.97082 | 307,600 | Experimental passing comparison |
| COHERE | B1 | 96/32/32 | 0.96727 | 208,895 | Experimental passing comparison |
| GIST | A1 | 64/64/16 | 0.91230 | 322,557 | Keep deployed baseline |
| GIST | A2 | 96/32/16 | 0.92790 | 357,323 | Experimental passing comparison |
| GIST | B1 | 64/32/16 | 0.91310 | 182,173 | Experimental passing comparison |

## 图表与复现路径

- `figures/LAION_TWO_VS_THREE.png`；矢量版 `figures/LAION_TWO_VS_THREE.pdf`。
- `figures/CROSS_TEMPLATE_RECALL_QPS.png`；矢量版 `figures/CROSS_TEMPLATE_RECALL_QPS.pdf`。
- `figures/ALLOCATOR_GENERALIZATION.png`；矢量版 `figures/ALLOCATOR_GENERALIZATION.pdf`。
- `figures/RECONSTRUCTION_VS_IP_ERROR.png`；矢量版 `figures/RECONSTRUCTION_VS_IP_ERROR.pdf`。
- `figures/ROTATION_BIAS_ABLATION.png`；矢量版 `figures/ROTATION_BIAS_ABLATION.pdf`。
- `figures/CALIBRATION_BUILD_OVERHEAD.png`；矢量版 `figures/CALIBRATION_BUILD_OVERHEAD.pdf`。

运行命令和绘图脚本见 `baseline/stpq/p1_method_validation/README.md`；原始时段记录位于各 `RAW.json` / `ORACLE_TIMING_RAW.json`，逐query命中与误差数组支持配对统计复算。
