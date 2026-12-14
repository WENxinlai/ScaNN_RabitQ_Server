# STPQ v3 位宽模板离线消融 / Bit-width template ablation

本实验只使用 CPU 与底库信息，未读取 query、GT 或检索评测文件，未使用 GPU。选型依据为固定PCA谱、同一常驻字节上限、32维对齐与预先固定的高斯标定。实测是残差重构 MSE，不是内积 RMSE、Recall 或 QPS。所有失败/不可行项保留。

## 核心结果：两套模板与更宽搜索空间

| dataset | bits | dims | resident_mib | ratio_vs_uniform8 | measured_ratio_vs_uniform8 | gap_vs_unconstrained_pct | gain_captured_pct |
|---|---|---|---|---|---|---|---|
| LAION | 10/8/7 | 32/448/32 | 518.765 | 0.770132 | 0.730144 | 7.48665 | 81.0796 |
| COHERE | 10/8/7 | 224/128/416 | 771.064 | 0.284442 | 0.23093 | 14.5176 | 95.2024 |
| GIST | 10/8/7 | 224/320/416 | 956.891 | 0.259022 | 0.219074 | 0 | 100 |

三集均按P2-A规则选中Mode B。Mode A在LAION的η/存储约束下不可行，在Cohere/GIST虽可行但理论误差高于Uniform8，所以这组CPU误差实验不能单独证明保留Mode A的必要性；FP16头部带来的GPU计算收益需另外用已有或后续内核基准支持。GIST的两模板选型达到本搜索空间的理论最优；LAION与Cohere有真实的模板限制代价，不能声称三集均无损。

| dataset | measured_gap_vs_theory_selected_stage1_hm_pct | measured_gain_captured_vs_theory_selected_stage1_hm_pct |
|---|---|---|
| LAION | 17.4354 | 71.3416 |
| COHERE | 10.1564 | 97.3061 |
| GIST | 0 | 100 |

上述实测参照是“理论选出的无约束点”的实测MSE，并非对全部候选实测后求出的真实MSE最优。

主列 gap/gain 使用无η三段下界；下面进一步区分粗排信息量约束，避免把放松约束的收益完全归因为模板数。负收益或大差距均原样报告，不预设两套模板接近全局最优。

| dataset | reference | bits | dims | ratio_vs_uniform8 | ours_gap_pct | gain_captured_pct |
|---|---|---|---|---|---|---|
| LAION | stage1_h | 9/8/7 | 224/96/192 | 0.873463 | -11.8301 | 181.661 |
| LAION | stage1_hm | 9/8/7 | 96/352/64 | 0.71649 | 7.48665 | 81.0796 |
| LAION | no_eta | 9/8/7 | 96/352/64 | 0.71649 | 7.48665 | 81.0796 |
| COHERE | stage1_h | 10/7/6 | 352/160/256 | 0.248649 | 14.395 | 95.2362 |
| COHERE | stage1_hm | 10/9/7 | 96/256/416 | 0.248382 | 14.5176 | 95.2024 |
| COHERE | no_eta | 10/9/7 | 96/256/416 | 0.248382 | 14.5176 | 95.2024 |
| GIST | stage1_h | 10/8/7 | 224/320/416 | 0.259022 | 0 | 100 |
| GIST | stage1_hm | 10/8/7 | 224/320/416 | 0.259022 | 0 | 100 |
| GIST | no_eta | 10/8/7 | 224/320/416 | 0.259022 | 0 | 100 |

H-only参照比Mode B的H+M约束更严格；LAION的负gap及超过100%的gain是可行域不同所致，不代表优于相同约束下的全局最优。

## 两段与三段 / Two-tier versus three-tier

| dataset | two_bits | two_dims | two_ratio | three_h_gain_over_two_pct | three_hm_gain_over_two_pct | ours_gain_over_two_pct |
|---|---|---|---|---|---|---|
| LAION | 9/7 | 288/224 | 0.921524 | 5.21535 | 22.2494 | 16.4284 |
| COHERE | 9/7 | 416/352 | 0.304424 | 18.3216 | 18.409 | 6.56397 |
| GIST | 9/7 | 512/448 | 0.353439 | 26.7138 | 26.7138 | 26.7138 |

three_h与two均约束首段能量≥η；three_hm允许前两段参与粗排，额外放松了计算结构约束，不能把差额都称为第三段本身的独立收益。无η两段下界见完整表。

## 相近模板 / Neighboring templates

| dataset | template | dims | theory_ratio | measured_ratio | status |
|---|---|---|---|---|---|
| LAION | 10/8/7 | 32/448/32 | 0.770132 | 0.730144 | feasible |
| LAION | 9/8/7 | 96/352/64 | 0.71649 | 0.621742 | feasible |
| LAION | 10/8/6 | 32/448/32 | 0.848579 | 0.773976 | feasible |
| LAION | 12/8/6 | 32/416/64 | 1.08377 | 0.938 | feasible |
| COHERE | 10/8/7 | 224/128/416 | 0.284442 | 0.23093 | feasible |
| COHERE | 9/8/7 | 352/96/320 | 0.303914 | 0.264612 | feasible |
| COHERE | 10/8/6 | 288/192/288 | 0.253685 | 0.212808 | feasible |
| COHERE | 12/8/6 | 160/288/320 | 0.443443 | 0.38117 | feasible |
| GIST | 10/8/7 | 224/320/416 | 0.259022 | 0.219074 | feasible |
| GIST | 9/8/7 | 352/288/320 | 0.338299 | 0.286079 | feasible |
| GIST | 10/8/6 | 224/512/224 | 0.283423 | 0.241186 | feasible |
| GIST | 12/8/6 | 128/576/256 | 0.36985 | 0.330577 | feasible |

LAION：10/8/7 相对 9:8:7 的理论误差变化 +7.49%；实测变化 +17.44%；10/8/7 相对 12:8:6 的理论误差变化 -28.94%；实测变化 -22.16%；负值表示10/8/7更低，正值表示更高。

COHERE：10/8/7 相对 9:8:7 的理论误差变化 -6.41%；实测变化 -12.73%；10/8/7 相对 12:8:6 的理论误差变化 -35.86%；实测变化 -39.42%；负值表示10/8/7更低，正值表示更高。

GIST：10/8/7 相对 9:8:7 的理论误差变化 -23.43%；实测变化 -23.42%；10/8/7 相对 12:8:6 的理论误差变化 -29.97%；实测变化 -33.73%；负值表示10/8/7更低，正值表示更高。

这些模板均按相同字节上限优化切分，但实际使用字节、粗排维数可能不同；实际字节见CSV。两模板限制是实现范围选择，不能只凭硬件对齐宣称其量化误差最优：本轮所有切分都32维对齐，尚未测其他位宽的GPU解包/WMMA成本。

## 代理模型保真度 / Surrogate fidelity

| dataset | unique_configs | spearman | pearson | log_pearson | pairwise_agreement | discordant_pairs |
|---|---|---|---|---|---|---|
| LAION | 7 | 0.857143 | 0.910638 | 0.92107 | 0.857143 | 3 |
| COHERE | 9 | 0.983333 | 0.997529 | 0.997691 | 0.972222 | 1 |
| GIST | 7 | 1 | 0.995194 | 0.997126 | 1 | 0 |

相关系数对实际相同的(bits,dims)去重；Spearman采用并列平均秩，Pearson基于未取对数的归一化误差，补充log-Pearson避免大误差点掩盖近邻排序问题。成对一致率排除并列，不以高相关系数替代逐模板排序证据。选择由理论锁定，实测不反馈重新选型。

## η 敏感性 / Sensitivity

| dataset | eta | bits | dims | ratio_vs_uniform8 | gap_vs_unconstrained_pct | gain_captured_pct |
|---|---|---|---|---|---|---|
| LAION | 0.65 | 10/8/7 | 32/448/32 | 0.770132 | 7.48665 | 81.0796 |
| LAION | 0.7 | 10/8/7 | 32/448/32 | 0.770132 | 7.48665 | 81.0796 |
| LAION | 0.75 | 10/8/7 | 32/448/32 | 0.770132 | 7.48665 | 81.0796 |
| COHERE | 0.65 | 10/8/7 | 224/128/416 | 0.284442 | 14.5176 | 95.2024 |
| COHERE | 0.7 | 10/8/7 | 224/128/416 | 0.284442 | 14.5176 | 95.2024 |
| COHERE | 0.75 | 10/8/7 | 224/128/416 | 0.284442 | 14.5176 | 95.2024 |
| GIST | 0.65 | 10/8/7 | 224/320/416 | 0.259022 | 0 | 100 |
| GIST | 0.7 | 10/8/7 | 224/320/416 | 0.259022 | 0 | 100 |
| GIST | 0.75 | 10/8/7 | 224/320/416 | 0.259022 | 0 | 100 |

## 定义、实现与审计

|中文|English|定义|
|---|---|---|
|理论段失真|Theoretical segment distortion|c(b) × segment eigenvalue sum × 4^(-b)|
|重构误差|Normalized residual reconstruction MSE|Σ‖r−r_hat‖² / Σ‖r‖²，FP64累计|
|误差差距|Gap to unconstrained optimum|(ours / lower_bound − 1) × 100%|
|降误差捕获率|Gain captured|(uniform8 − ours)/(uniform8 − lower_bound) × 100%|
|粗排信息量|Stage 1 energy fraction|首段H或前两段H+M的累计特征值比例|

- “无约束”仅指严格递减整数位宽的两/三段搜索，仍有正32维切分和常驻显存约束；不等于任意逐维位宽分配的全局最优。
- resident()直接复用冻结P2-A函数，完整保留metadata、scale和β空间。FP16无scale，理论误差为零；实测有FP16舍入。没有用β校正残差重构，这个指标不含查询方向。
- 量化器严格复现41档[.55,1] cosine-optimal midrise + FP32 LS scale；2–15bit均真实整数码字及紧凑打包/解包，14/15bit使用int32。4/7/8/10bit常数与历史逐浮点值相等，三集×三η的P2-A选型逐字段一致（不比较求解耗时）。
- 每集固定10000条非零底库残差；PCA来自100000条底库残差二阶矩。评估样本可能与PCA训练样本重叠，不能将本实验称为独立留出泛化验证。样本ID/输入SHA全部保留。
- 每段包括FP16均做seed100+段号的FP64高斯QR，按QR对角符号规范化；相同段长/段号复用同一旋转。量化输入FP32，最终逆旋转回原坐标计MSE，另外保留投影空间SSE。单一种子，不提供不存在的误差棒或统计显著性。
- 原P2-A文件未修改；文件访问白名单及拒绝query/GT/GPU设备自检记录于RESULTS.json。SELECTION_LOCK实际位置为p2a_validation/allocator/SELECTION_LOCK.json。
- 环境缺SciPy的首次启动在读取实验输入前退出；随后严格白名单拦截了NumPy的zipfile标准库延迟导入。两次日志保留在attempts，预加载标准库后复用已通过的标定/理论锁继续，白名单未放宽。采用标准NumPy平均秩/相关系数实现，无新增依赖。

## 完整理论汇总

| dataset | scheme | status | bits | dims | resident_mib | ratio_vs_uniform8 | measured_ratio_vs_uniform8 |
|---|---|---|---|---|---|---|---|
| LAION | uniform_8bit | feasible | 8 | 512 | 507.43 | 1 | 1 |
| LAION | unconstrained_2tier | feasible | 9/7 | 288/224 | 518.765 | 0.921524 | 0.810115 |
| LAION | unconstrained_2tier_no_eta | feasible | 9/8 | 64/448 | 518.765 | 0.712472 | N/A |
| LAION | template_16:8:4 | infeasible | N/A | N/A | N/A | N/A | N/A |
| LAION | template_16:8:5 | infeasible | N/A | N/A | N/A | N/A | N/A |
| LAION | template_16:8:6 | infeasible | N/A | N/A | N/A | N/A | N/A |
| LAION | template_16:6:4 | infeasible | N/A | N/A | N/A | N/A | N/A |
| LAION | template_12:8:4 | feasible | 12/8/4 | 224/64/224 | 514.987 | 40.2855 | N/A |
| LAION | template_10:8:7 | feasible | 10/8/7 | 32/448/32 | 518.765 | 0.770132 | 0.730144 |
| LAION | template_9:8:7 | feasible | 9/8/7 | 96/352/64 | 518.765 | 0.71649 | 0.621742 |
| LAION | template_10:8:6 | feasible | 10/8/6 | 32/448/32 | 514.987 | 0.848579 | 0.773976 |
| LAION | template_11:8:6 | feasible | 11/8/6 | 32/448/32 | 518.765 | 0.836088 | N/A |
| LAION | template_12:8:6 | feasible | 12/8/6 | 32/416/64 | 514.987 | 1.08377 | 0.938 |
| LAION | template_12:8:5 | feasible | 12/8/5 | 32/448/32 | 518.765 | 1.13502 | N/A |
| LAION | ours_2templates | feasible | 10/8/7 | 32/448/32 | 518.765 | 0.770132 | 0.730144 |
| LAION | unconstrained_3tier_stage1_h | feasible | 9/8/7 | 224/96/192 | 518.765 | 0.873463 | 0.724602 |
| LAION | unconstrained_3tier_stage1_hm | feasible | 9/8/7 | 96/352/64 | 518.765 | 0.71649 | 0.621742 |
| LAION | unconstrained_3tier_no_eta | feasible | 9/8/7 | 96/352/64 | 518.765 | 0.71649 | N/A |
| COHERE | uniform_8bit | feasible | 8 | 768 | 759.62 | 1 | 1 |
| COHERE | unconstrained_2tier | feasible | 9/7 | 416/352 | 771.064 | 0.304424 | 0.274362 |
| COHERE | unconstrained_2tier_no_eta | feasible | 9/7 | 416/352 | 771.064 | 0.304424 | N/A |
| COHERE | template_16:8:4 | feasible | 16/8/4 | 160/288/320 | 763.435 | 2.76412 | 2.34639 |
| COHERE | template_16:8:5 | feasible | 16/8/5 | 160/192/416 | 767.249 | 1.89338 | N/A |
| COHERE | template_16:8:6 | infeasible | N/A | N/A | N/A | N/A | N/A |
| COHERE | template_16:6:4 | feasible | 16/6/4 | 192/416/160 | 771.064 | 3.88863 | N/A |
| COHERE | template_12:8:4 | feasible | 12/8/4 | 160/448/160 | 767.249 | 0.954695 | N/A |
| COHERE | template_10:8:7 | feasible | 10/8/7 | 224/128/416 | 771.064 | 0.284442 | 0.23093 |
| COHERE | template_9:8:7 | feasible | 9/8/7 | 352/96/320 | 771.064 | 0.303914 | 0.264612 |
| COHERE | template_10:8:6 | feasible | 10/8/6 | 288/192/288 | 767.249 | 0.253685 | 0.212808 |
| COHERE | template_11:8:6 | feasible | 11/8/6 | 224/224/320 | 771.064 | 0.329205 | N/A |
| COHERE | template_12:8:6 | feasible | 12/8/6 | 160/288/320 | 767.249 | 0.443443 | 0.38117 |
| COHERE | template_12:8:5 | feasible | 12/8/5 | 128/480/160 | 771.064 | 0.540932 | N/A |
| COHERE | ours_2templates | feasible | 10/8/7 | 224/128/416 | 771.064 | 0.284442 | 0.23093 |
| COHERE | unconstrained_3tier_stage1_h | feasible | 10/7/6 | 352/160/256 | 771.064 | 0.248649 | 0.204926 |
| COHERE | unconstrained_3tier_stage1_hm | feasible | 10/9/7 | 96/256/416 | 771.064 | 0.248382 | 0.209638 |
| COHERE | unconstrained_3tier_no_eta | feasible | 10/9/7 | 96/256/416 | 771.064 | 0.248382 | N/A |
| GIST | uniform_8bit | feasible | 8 | 960 | 945.447 | 1 | 1 |
| GIST | unconstrained_2tier | feasible | 9/7 | 512/448 | 956.891 | 0.353439 | 0.31955 |
| GIST | unconstrained_2tier_no_eta | feasible | 9/7 | 512/448 | 956.891 | 0.353439 | N/A |
| GIST | template_16:8:4 | feasible | 16/8/4 | 128/576/256 | 949.261 | 2.05212 | 1.73266 |
| GIST | template_16:8:5 | feasible | 16/8/5 | 128/512/320 | 956.891 | 1.00893 | N/A |
| GIST | template_16:8:6 | feasible | 16/8/6 | 128/352/480 | 956.891 | 0.73356 | N/A |
| GIST | template_16:6:4 | feasible | 16/6/4 | 224/608/128 | 956.891 | 2.63947 | N/A |
| GIST | template_12:8:4 | feasible | 12/8/4 | 128/704/128 | 953.076 | 0.789786 | N/A |
| GIST | template_10:8:7 | feasible | 10/8/7 | 224/320/416 | 956.891 | 0.259022 | 0.219074 |
| GIST | template_9:8:7 | feasible | 9/8/7 | 352/288/320 | 956.891 | 0.338299 | 0.286079 |
| GIST | template_10:8:6 | feasible | 10/8/6 | 224/512/224 | 953.076 | 0.283423 | 0.241186 |
| GIST | template_11:8:6 | feasible | 11/8/6 | 160/576/224 | 956.891 | 0.305418 | N/A |
| GIST | template_12:8:6 | feasible | 12/8/6 | 128/576/256 | 953.076 | 0.36985 | 0.330577 |
| GIST | template_12:8:5 | feasible | 12/8/5 | 128/672/160 | 956.891 | 0.459945 | N/A |
| GIST | ours_2templates | feasible | 10/8/7 | 224/320/416 | 956.891 | 0.259022 | 0.219074 |
| GIST | unconstrained_3tier_stage1_h | feasible | 10/8/7 | 224/320/416 | 956.891 | 0.259022 | 0.219074 |
| GIST | unconstrained_3tier_stage1_hm | feasible | 10/8/7 | 224/320/416 | 956.891 | 0.259022 | 0.219074 |
| GIST | unconstrained_3tier_no_eta | feasible | 10/8/7 | 224/320/416 | 956.891 | 0.259022 | N/A |

图：`TEMPLATE_OPTIMALITY.png`。蓝柱为理论相对其Uniform8，橙柱为实测相对其实测Uniform8，均越低越好；不能把两种归一化分母当成同一个绝对误差。
