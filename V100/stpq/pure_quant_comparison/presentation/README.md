# 纯量化结果展示版（2026-12-09）

仅从冻结原始 TRIALS.csv 聚合重绘，不启动新实验、不修改测量数据或旧四联图。每张图三列为 LAION / Cohere / GIST，横轴直接显示方法名称。Full FP16 从本版主图移除，原始参考数据仍保留在上级目录。

| 图片 | 上排 | 下排 | 结论 |
|---|---|---|---|
| [QUANTIZATION_TIME.png](QUANTIZATION_TIME.png) | 总量化准备时间 | 编码时间 | STPQ 总准备为 0.13 / 0.26 / 0.36 秒，相对 cuVS RaBitQ individual 加速 2.67 / 2.46 / 1.91×；本实现的 Residual PQ 准备最慢。 |
| [QUANTIZATION_MEMORY.png](QUANTIZATION_MEMORY.png) | 常驻索引 MiB | NVML 构建进程采样峰值 MiB | PQ 常驻最小，STPQ 常驻高于两种 RaBitQ；但 STPQ 进程采样峰值低于两种 RaBitQ，与 PQ 接近。常驻量和构建峰值不能混同。 |
| [QUANTIZATION_ERROR.png](QUANTIZATION_ERROR.png) | 随机 100,000 对 RMSE | 全部测试 query × 精确 Top100 近邻对 RMSE | STPQ 完整头尾恢复的随机/近邻误差在三集均低于 individual；近邻误差分别低 64.42% / 34.79% / 70.71%。当前 fast 输出包含已诊断的码—因子不一致，不能据异常推断 RaBitQ 算法固有误差。 |

- STPQ 蓝色、Residual PQ 绿色；cuVS individual/fast 使用深浅橙色，名称直接显示于横轴，三图保持一致。
- 柱顶标注统一小数点后两位，舍入仅作用于显示，不改变柱高、误差棒或 CSV。RMSE 统一按 ×10⁻⁵ 显示，如 3.97 表示 3.97×10⁻⁵，避免误显示为 0.00。
- 所有柱保留三次重复的均值 ± 样本标准差。时间与误差使用对数轴、每行三个数据集共享范围；显存使用线性轴。对数轴无法显示非正下界，相关误差棒截到所绘轴的正下限，截断清单在 VALIDATION.json；真实 SD 保留 PLOTTED_VALUES.csv。
- native fast 异常误差块及全部重复原样计入。原始诊断与范围说明见 [原报告](../REPORT.md)。各表示码率不同，本图不是等码率最优性实验；PQ 为 4D/256词、2 bits/dim。
- NVML 峰值包含输入、上下文和池，实际采样间隔可能大于请求的 10 ms。所有 72 根柱与冻结 SUMMARY.csv 重新核验，历史产物 SHA256 保持不变。

重绘命令：`/home/lwx/.conda/envs/TCR/bin/python -B draw/draw_pure_quant_comparison_presentation.py`
