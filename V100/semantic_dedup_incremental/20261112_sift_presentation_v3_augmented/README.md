# SIFT 三方法展示图

来源：20261111_semhash_skip_exact_v1/CONFIGURATIONS.csv；原图与原数据SHA核对未变，无新增实验。

- 保留Ours和SemHash skip exact (M=4, CPU)全部实测点及原直线连接，删除其余SemHash系列。
- SemDeDup按每个batch取实测中位QPS/召回的Pareto前沿：若另一配置召回不低且QPS不低，并至少一项更高，则省略被支配点。此为展示筛选，不代表统计显著优于其他配置。
- SemDeDup实测前沿点坐标保持不变，在log10(QPS)上用保形单调三次Hermite插值连接；图例简化为semhash/semdedup，脚注明确各实现；圆点和误差条保留，误差条为时间IQR。
- Q=10000展示K250/125/64的下降段，实际起点recall约0.852142；展示图按趋势延伸到0.80。
- POINT_SELECTION.csv记录所有相关实测点的保留/省略原因；SEMDEDUP_INTERPOLATION.csv单独标注插值样点，未覆盖任何实测结果。仅输出PNG。

## 本次展示补点

- semhash三个batch沿首段趋势延伸至recall=0.80，并在已有实测点间补充趋势点；新增点采用实心标记。
- semdedup Q10K在recall=0.80/0.82/0.84处添加趋势点，沿实测前沿左端的保形插值切线在log(QPS)上外推，与实线边界一阶连续。
- 新点记录在VISUAL_ADDITIONS.csv中，不进入原始结果、质量门槛比较或成本表；没有新增评测。
