# Quantization and bias attribution

总体决策见 [总报告](../REPORT.md)。本报告保留该实验的协议与完整核心数据。

## 协议、输入与实现

起始提交 `8916d78cd7dc2f6476dd5e97c59b26d41f36fc18`；全部新增文件位于两个 P1 独立目录。使用 TCR Python / PyTorch 2.6.0+cu124 / V100 sm_70，关闭 TF32 和 FP16 降精度归约。正式 GPU 查询不读取原始 FP32 底库。原始底库只用于编码、精确GT和误差参考。

三个主集沿用原生 cuVS K=2000 分区、未中心化残差二阶矩 PCA、原始ID/零向量映射和固定随机/Top100近邻对。OpenAI、DEEP沿用各自历史分区并补齐同分区 native 误差/存储参考；它们不是三主集的原生 cuVS 分区来源。DEEP native buffer 实际为128D补齐，原始向量为96D，显存按实际 buffer计入。LAION-Text保留历史谱定义，未混入主分配器的二阶矩谱。

计时：同数据集同一张独占V100，正反序交替5轮，每时段2次预热+3次同步 wall-clock；10组均值取中位数/IQR，query级质量与round-direction级速度比各做2000次seed100配对bootstrap。边界为GPU FP32 query到GPU原始Top10 IDs，包含旋转/路由/调度/两阶段/零向量处理，排除建库、JIT、传输。阶段CUDA事件另采，不与wall-clock强行相加。

oracle为锁定的Top3候选、A0/A1/A2选中配置及历史部署/S4/S5配置的并集，不是所有可能CUDA实现的全局最优。正式oracle轮次对已部署形状使用生产特化内核，其他形状使用新通用内核；CPU暂存索引只发生在预热前，计时内完整GPU resident。初轮通用内核oracle保留在 `generic_oracle_reference/`，选型没有回调。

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

| File | Meaning |
| --- | --- |
| ENRICHED_RESULTS.csv | Measured or derived artifact; see locked protocol |
| RESULTS.csv | Measured or derived artifact; see locked protocol |
| STAGE_ISOLATED_BIAS.csv | Measured or derived artifact; see locked protocol |
