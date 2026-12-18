# P0-2：执行约束分配器

原始 S0 三集选型完全复现，4/7/8/10-bit 高斯常数逐值相同；同输入独立CPU进程重跑，全部候选、选型、标定文件及解压后的整数网格逐字相同。初次CPU分配器先运行自身隔离/标定自检；随后完整CPU/GPU preflight结束，再做独立进程重跑验证，见REPLAY_VERIFICATION.json。所有命名模板6313个切分、完整整数位宽空间695240个执行映射候选均保留（含不可行点）。

D(θ)=Σ c(b)·Σλ(segment)·4⁻ᵇ；FP16 理论失真记0，真实舍入并非0。谱来自冻结未中心化残差二阶矩，未混用 Section 3 的中心化协方差。高斯标定 seed100、8192×256、41档rho∈[0.55,1]、最优余弦截断+FP32 LS scale，整数2–15-bit，14/15-bit中间码用int32。

S0=原规则（η=.70、Mode A 必须优于均匀8bit且优先A）；S1=仅完整显存；S2=再加payload≤8bit/dim；S3=再加E1≥.70；S4=再加Stage1≤256D；S5=再加冻结kernel支持。S1–S5 不优先A，统一最小化理论失真。其最佳点的 deployment_status 始终按完整S4/S5判定，故S1行选型PASS与部署INFEASIBLE可以同时成立。

| Dataset | Rule | Scope | Count | Selection | Bits | Dims | Stage1 D | Distortion | Ratio / U8 | Deployment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAION | S0 | original | — | selected | [10, 8, 7] | [32, 448, 32] | 480 | 1.26071e-05 | — | — |
| LAION | S1 | A | 35 | PASS | [16, 8, 4] | [32, 416, 64] | 32 | 9.82868e-05 | 6.00406 | INFEASIBLE |
| LAION | S1 | B | 40 | PASS | [10, 8, 7] | [32, 448, 32] | 480 | 1.26071e-05 | 0.770132 | INFEASIBLE |
| LAION | S1 | A_or_B | 75 | PASS | [10, 8, 7] | [32, 448, 32] | 480 | 1.26071e-05 | 0.770132 | INFEASIBLE |
| LAION | S2 | A | 35 | PASS | [16, 8, 4] | [32, 416, 64] | 32 | 9.82868e-05 | 6.00406 | INFEASIBLE |
| LAION | S2 | B | 35 | PASS | [10, 8, 7] | [32, 416, 64] | 448 | 1.34367e-05 | 0.820809 | INFEASIBLE |
| LAION | S2 | A_or_B | 70 | PASS | [10, 8, 7] | [32, 416, 64] | 448 | 1.34367e-05 | 0.820809 | INFEASIBLE |
| LAION | S3 | A | 0 | INFEASIBLE | — | — | — | — | — | — |
| LAION | S3 | B | 20 | PASS | [10, 8, 7] | [32, 416, 64] | 448 | 1.34367e-05 | 0.820809 | INFEASIBLE |
| LAION | S3 | A_or_B | 20 | PASS | [10, 8, 7] | [32, 416, 64] | 448 | 1.34367e-05 | 0.820809 | INFEASIBLE |
| LAION | S4 | A | 0 | INFEASIBLE | — | — | — | — | — | — |
| LAION | S4 | B | 8 | PASS | [10, 8, 7] | [128, 128, 256] | 256 | 1.88728e-05 | 1.15289 | DEPLOYABLE_NOW |
| LAION | S4 | A_or_B | 8 | PASS | [10, 8, 7] | [128, 128, 256] | 256 | 1.88728e-05 | 1.15289 | DEPLOYABLE_NOW |
| LAION | S5 | A | 0 | INFEASIBLE | — | — | — | — | — | — |
| LAION | S5 | B | 1 | PASS | [10, 8, 7] | [128, 128, 256] | 256 | 1.88728e-05 | 1.15289 | DEPLOYABLE_NOW |
| LAION | S5 | A_or_B | 1 | PASS | [10, 8, 7] | [128, 128, 256] | 256 | 1.88728e-05 | 1.15289 | DEPLOYABLE_NOW |
| COHERE | S0 | original | — | selected | [10, 8, 7] | [224, 128, 416] | 352 | 2.9748e-06 | — | — |
| COHERE | S1 | A | 84 | PASS | [16, 8, 4] | [32, 672, 64] | 32 | 9.79179e-06 | 0.936263 | INFEASIBLE |
| COHERE | S1 | B | 92 | PASS | [10, 8, 7] | [224, 128, 416] | 352 | 2.9748e-06 | 0.284442 | INFEASIBLE |
| COHERE | S1 | A_or_B | 176 | PASS | [10, 8, 7] | [224, 128, 416] | 352 | 2.9748e-06 | 0.284442 | INFEASIBLE |
| COHERE | S2 | A | 84 | PASS | [16, 8, 4] | [32, 672, 64] | 32 | 9.79179e-06 | 0.936263 | INFEASIBLE |
| COHERE | S2 | B | 84 | PASS | [10, 8, 7] | [192, 192, 384] | 384 | 3.29731e-06 | 0.31528 | INFEASIBLE |
| COHERE | S2 | A_or_B | 168 | PASS | [10, 8, 7] | [192, 192, 384] | 384 | 3.29731e-06 | 0.31528 | INFEASIBLE |
| COHERE | S3 | A | 18 | PASS | [16, 8, 4] | [160, 288, 320] | 160 | 2.89082e-05 | 2.76412 | DEPLOYABLE_NOW |
| COHERE | S3 | B | 78 | PASS | [10, 8, 7] | [192, 192, 384] | 384 | 3.29731e-06 | 0.31528 | INFEASIBLE |
| COHERE | S3 | A_or_B | 96 | PASS | [10, 8, 7] | [192, 192, 384] | 384 | 3.29731e-06 | 0.31528 | INFEASIBLE |
| COHERE | S4 | A | 18 | PASS | [16, 8, 4] | [160, 288, 320] | 160 | 2.89082e-05 | 2.76412 | DEPLOYABLE_NOW |
| COHERE | S4 | B | 22 | PASS | [10, 8, 7] | [224, 32, 512] | 256 | 5.34725e-06 | 0.511289 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4 | A_or_B | 40 | PASS | [10, 8, 7] | [224, 32, 512] | 256 | 5.34725e-06 | 0.511289 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S5 | A | 18 | PASS | [16, 8, 4] | [160, 288, 320] | 160 | 2.89082e-05 | 2.76412 | DEPLOYABLE_NOW |
| COHERE | S5 | B | 0 | INFEASIBLE | — | — | — | — | — | — |
| COHERE | S5 | A_or_B | 18 | PASS | [16, 8, 4] | [160, 288, 320] | 160 | 2.89082e-05 | 2.76412 | DEPLOYABLE_NOW |
| GIST | S0 | original | — | selected | [10, 8, 7] | [224, 320, 416] | 544 | 1.89945e-06 | — | — |
| GIST | S1 | A | 135 | PASS | [16, 8, 4] | [32, 864, 64] | 32 | 5.71364e-06 | 0.779152 | INFEASIBLE |
| GIST | S1 | B | 145 | PASS | [10, 8, 7] | [224, 320, 416] | 544 | 1.89945e-06 | 0.259022 | INFEASIBLE |
| GIST | S1 | A_or_B | 280 | PASS | [10, 8, 7] | [224, 320, 416] | 544 | 1.89945e-06 | 0.259022 | INFEASIBLE |
| GIST | S2 | A | 135 | PASS | [16, 8, 4] | [32, 864, 64] | 32 | 5.71364e-06 | 0.779152 | INFEASIBLE |
| GIST | S2 | B | 135 | PASS | [10, 8, 7] | [224, 288, 448] | 512 | 2.00109e-06 | 0.272882 | INFEASIBLE |
| GIST | S2 | A_or_B | 270 | PASS | [10, 8, 7] | [224, 288, 448] | 512 | 2.00109e-06 | 0.272882 | INFEASIBLE |
| GIST | S3 | A | 63 | PASS | [16, 8, 4] | [128, 576, 256] | 128 | 1.50485e-05 | 2.05212 | DEPLOYABLE_NOW |
| GIST | S3 | B | 132 | PASS | [10, 8, 7] | [224, 288, 448] | 512 | 2.00109e-06 | 0.272882 | INFEASIBLE |
| GIST | S3 | A_or_B | 195 | PASS | [10, 8, 7] | [224, 288, 448] | 512 | 2.00109e-06 | 0.272882 | INFEASIBLE |
| GIST | S4 | A | 60 | PASS | [16, 8, 4] | [128, 576, 256] | 128 | 1.50485e-05 | 2.05212 | DEPLOYABLE_NOW |
| GIST | S4 | B | 25 | PASS | [10, 8, 7] | [224, 32, 704] | 256 | 3.85504e-06 | 0.5257 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4 | A_or_B | 85 | PASS | [10, 8, 7] | [224, 32, 704] | 256 | 3.85504e-06 | 0.5257 | REQUIRES_KERNEL_EXTENSION |
| GIST | S5 | A | 60 | PASS | [16, 8, 4] | [128, 576, 256] | 128 | 1.50485e-05 | 2.05212 | DEPLOYABLE_NOW |
| GIST | S5 | B | 0 | INFEASIBLE | — | — | — | — | — | — |
| GIST | S5 | A_or_B | 60 | PASS | [16, 8, 4] | [128, 576, 256] | 128 | 1.50485e-05 | 2.05212 | DEPLOYABLE_NOW |

## S4 独立预期复核

| Dataset | Mode | Feasible count | Best dims | Check |
| --- | --- | --- | --- | --- |
| LAION | A | 0 | — | PASS |
| LAION | B | 8 | [128, 128, 256] | PASS |
| COHERE | A | 18 | [160, 288, 320] | PASS |
| COHERE | B | 22 | [224, 32, 512] | PASS |
| GIST | A | 60 | [128, 576, 256] | PASS |
| GIST | B | 25 | [224, 32, 704] | PASS |

LAION 新约束自动找回128/128/256。Cohere/GIST 的Mode A重新进入可行域，但跨模式纯失真最优仍是B；其B形状并非当前CUDA支持。S5只能选择Cohere A160/288/320与GIST A128/576/256，说明“形状可执行”仍不能保证检索质量。

## 每项约束对候选数量的影响

| Dataset | Rule | Scope | Count |
| --- | --- | --- | --- |
| LAION | S1 | A | 35 |
| LAION | S1 | B | 40 |
| LAION | S1 | A_or_B | 75 |
| LAION | S1 | all_templates | 450 |
| LAION | S2 | A | 35 |
| LAION | S2 | B | 35 |
| LAION | S2 | A_or_B | 70 |
| LAION | S2 | all_templates | 434 |
| LAION | S3 | A | 0 |
| LAION | S3 | B | 20 |
| LAION | S3 | A_or_B | 20 |
| LAION | S3 | all_templates | 273 |
| LAION | S4 | A | 0 |
| LAION | S4 | B | 8 |
| LAION | S4 | A_or_B | 8 |
| LAION | S4 | all_templates | 74 |
| LAION | S5 | A | 0 |
| LAION | S5 | B | 1 |
| LAION | S5 | A_or_B | 1 |
| LAION | S5 | all_templates | 1 |
| COHERE | S1 | A | 84 |
| COHERE | S1 | B | 92 |
| COHERE | S1 | A_or_B | 176 |
| COHERE | S1 | all_templates | 1029 |
| COHERE | S2 | A | 84 |
| COHERE | S2 | B | 84 |
| COHERE | S2 | A_or_B | 168 |
| COHERE | S2 | all_templates | 1005 |
| COHERE | S3 | A | 18 |
| COHERE | S3 | B | 78 |
| COHERE | S3 | A_or_B | 96 |
| COHERE | S3 | all_templates | 845 |
| COHERE | S4 | A | 18 |
| COHERE | S4 | B | 22 |
| COHERE | S4 | A_or_B | 40 |
| COHERE | S4 | all_templates | 162 |
| COHERE | S5 | A | 18 |
| COHERE | S5 | B | 0 |
| COHERE | S5 | A_or_B | 18 |
| COHERE | S5 | all_templates | 18 |
| GIST | S1 | A | 135 |
| GIST | S1 | B | 145 |
| GIST | S1 | A_or_B | 280 |
| GIST | S1 | all_templates | 1620 |
| GIST | S2 | A | 135 |
| GIST | S2 | B | 135 |
| GIST | S2 | A_or_B | 270 |
| GIST | S2 | all_templates | 1589 |
| GIST | S3 | A | 63 |
| GIST | S3 | B | 132 |
| GIST | S3 | A_or_B | 195 |
| GIST | S3 | all_templates | 1430 |
| GIST | S4 | A | 60 |
| GIST | S4 | B | 25 |
| GIST | S4 | A_or_B | 85 |
| GIST | S4 | all_templates | 240 |
| GIST | S5 | A | 60 |
| GIST | S5 | B | 0 |
| GIST | S5 | A_or_B | 60 |
| GIST | S5 | all_templates | 60 |

## 相近模板及固定LAION 256D对照

| Dataset | Rule | Template | Scope | Count | Status | Dims | Stage1 D | Ratio / U8 | Deployment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LAION | S4_template | [16, 8, 4] | template | 0 | INFEASIBLE | — | — | — | — |
| LAION | S4_h256 | [16, 8, 4] | template | 0 | INFEASIBLE | — | — | — | — |
| LAION | S4_template | [10, 8, 7] | template | 8 | PASS | [128, 128, 256] | 256 | 1.15289 | DEPLOYABLE_NOW |
| LAION | S4_h256 | [10, 8, 7] | template | 4 | PASS | [128, 128, 256] | 256 | 1.15289 | DEPLOYABLE_NOW |
| LAION | S4_template | [9, 8, 7] | template | 13 | PASS | [224, 32, 256] | 256 | 1.1213 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_h256 | [9, 8, 7] | template | 7 | PASS | [224, 32, 256] | 256 | 1.1213 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_template | [10, 8, 6] | template | 13 | PASS | [224, 32, 256] | 256 | 3.61422 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_h256 | [10, 8, 6] | template | 7 | PASS | [224, 32, 256] | 256 | 3.61422 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_template | [12, 8, 6] | template | 8 | PASS | [128, 128, 256] | 256 | 3.75008 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_h256 | [12, 8, 6] | template | 4 | PASS | [128, 128, 256] | 256 | 3.75008 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_template | [12, 8, 4] | template | 13 | PASS | [224, 32, 256] | 256 | 50.0213 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_h256 | [12, 8, 4] | template | 7 | PASS | [224, 32, 256] | 256 | 50.0213 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_template | [16, 8, 6] | template | 0 | INFEASIBLE | — | — | — | — |
| LAION | S4_h256 | [16, 8, 6] | template | 0 | INFEASIBLE | — | — | — | — |
| LAION | S4_template | [9, 7] | template | 2 | PASS | [256, 256] | 256 | 1.08487 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_h256 | [9, 7] | template | 1 | PASS | [256, 256] | 256 | 1.08487 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_template | [8, 4] | template | 2 | PASS | [256, 256] | 256 | 50.7447 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_h256 | [8, 4] | template | 1 | PASS | [256, 256] | 256 | 50.7447 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_template | [8, 8] | template | 2 | PASS | [224, 288] | 224 | 1 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_h256 | [8, 8] | template | 1 | PASS | [256, 256] | 256 | 1 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_template | [8, 8, 8] | template | 13 | PASS | [96, 128, 288] | 224 | 1 | REQUIRES_KERNEL_EXTENSION |
| LAION | S4_h256 | [8, 8, 8] | template | 7 | PASS | [32, 224, 256] | 256 | 1 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4_template | [16, 8, 4] | template | 18 | PASS | [160, 288, 320] | 160 | 2.76412 | DEPLOYABLE_NOW |
| COHERE | S4_template | [10, 8, 7] | template | 22 | PASS | [224, 32, 512] | 256 | 0.511289 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4_template | [9, 8, 7] | template | 22 | PASS | [224, 32, 512] | 256 | 0.67066 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4_template | [10, 8, 6] | template | 22 | PASS | [224, 32, 512] | 256 | 1.72404 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4_template | [12, 8, 6] | template | 22 | PASS | [224, 32, 512] | 256 | 1.67428 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4_template | [12, 8, 4] | template | 22 | PASS | [224, 32, 512] | 256 | 23.0992 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4_template | [16, 8, 6] | template | 0 | INFEASIBLE | — | — | — | — |
| COHERE | S4_template | [9, 7] | template | 4 | PASS | [256, 512] | 256 | 0.635225 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4_template | [8, 4] | template | 4 | PASS | [256, 512] | 256 | 23.9448 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4_template | [8, 8] | template | 4 | PASS | [160, 608] | 160 | 1 | REQUIRES_KERNEL_EXTENSION |
| COHERE | S4_template | [8, 8, 8] | template | 22 | PASS | [32, 128, 608] | 160 | 1 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [16, 8, 4] | template | 60 | PASS | [128, 576, 256] | 128 | 2.05212 | DEPLOYABLE_NOW |
| GIST | S4_template | [10, 8, 7] | template | 25 | PASS | [224, 32, 704] | 256 | 0.5257 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [9, 8, 7] | template | 25 | PASS | [224, 32, 704] | 256 | 0.687797 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [10, 8, 6] | template | 25 | PASS | [224, 32, 704] | 256 | 1.8491 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [12, 8, 6] | template | 25 | PASS | [224, 32, 704] | 256 | 1.7985 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [12, 8, 4] | template | 25 | PASS | [224, 32, 704] | 256 | 25.1783 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [16, 8, 6] | template | 15 | PASS | [128, 320, 512] | 128 | 0.826514 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [9, 7] | template | 5 | PASS | [256, 704] | 256 | 0.670349 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [8, 4] | template | 5 | PASS | [256, 704] | 256 | 26.0383 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [8, 8] | template | 5 | PASS | [128, 832] | 128 | 1 | REQUIRES_KERNEL_EXTENSION |
| GIST | S4_template | [8, 8, 8] | template | 25 | PASS | [32, 96, 832] | 128 | 1 | REQUIRES_KERNEL_EXTENSION |

## 全整数三段理论下界

| Dataset | Layout | Count | Bits | Dims | Stage1 D | Ratio / U8 |
| --- | --- | --- | --- | --- | --- | --- |
| LAION | h | 1584 | [9, 8, 7] | [224, 64, 224] | 224 | 0.9909940300229684 |
| LAION | hm | 3304 | [9, 8, 7] | [224, 32, 256] | 256 | 1.1213028917160583 |
| COHERE | h | 13165 | [10, 8, 6] | [256, 256, 256] | 256 | 0.26066363140483534 |
| COHERE | hm | 7312 | [10, 9, 7] | [224, 32, 512] | 256 | 0.47585380275749245 |
| GIST | h | 26398 | [10, 8, 7] | [224, 288, 448] | 224 | 0.2728819673546056 |
| GIST | hm | 8742 | [12, 10, 7] | [96, 160, 704] | 256 | 0.4637365847204221 |

以上是同存储/码长/E1/256D约束下理论下界，未做其查询质量验证，也不等于可部署配置。全部候选见ALL_INTEGER_CANDIDATES.csv.gz。

## 真实kernel边界与隔离审计

Mode A：FP16 head≤256且16对齐，中段uint8/远尾uint4且各维度4对齐，R≤128；本轮切分统一32对齐。Mode B：当前固定512D、128/128/256、160/128/224B stride、256D粗排、R≤256。两者local_k∈{12,16,32,64,128}、top_c≤2000；共享内存上界和源码SHA见KERNEL_SUPPORT_AUDIT.json。不能把Cohere/GIST上的B理论点标成DEPLOYABLE_NOW。

DEPLOYABLE_NOW是静态CUDA形状兼容；冻结build.py本身只构建指定主点，其他A切分可能还需Python布局适配，本轮没有新CUDA实测。选择器文件访问白名单只有SPECTRA_ONLY.json和旧base-only SELECTION_LOCK.json，query/GT/Recall/QPS文件均未读取，禁止路径自检已阻断；新SELECTION_LOCK已封存SHA256。
