# SIFT 三方法展示图

来源：20261111_semhash_skip_exact_v1/CONFIGURATIONS.csv；原图与原数据SHA核对未变，无新增实验。

- 保留Ours和SemHash skip exact (M=4, CPU)全部实测点及原直线连接，删除其余SemHash系列。
- SemDeDup按每个batch取实测中位QPS/召回的Pareto前沿：若另一配置召回不低且QPS不低，并至少一项更高，则省略被支配点。此为展示筛选，不代表统计显著优于其他配置。
- SemDeDup实测前沿点坐标保持不变，在log10(QPS)上用保形单调三次Hermite插值连接；图例简化为semhash/semdedup，脚注明确各实现；实心圆点为实测值，误差条保留时间IQR。曲线中间位置是视觉插值，不可用来宣称未测配置的性能。
- Q=10000展示K250/125/64的下降段，实际起点recall约0.852142；本次按用户要求向0.80/0.82/0.84延长趋势。该虚线外推段只是展示估计，实测峰值前的上升支仍省略。
- POINT_SELECTION.csv记录所有相关实测点的保留/省略原因；SEMDEDUP_INTERPOLATION.csv单独标注插值样点，未覆盖任何实测结果。仅输出PNG。

## 本次展示补点

- 当前图已备份到before_augmentation/QPS_RECALL.png；此前审计与CSV也完整备份。
- semhash三个batch各补8个空心插值点，在已有实测点间按log10(QPS)线性插值；包括相同召回的竖直线段。原测量坐标和连接线保持不变。
- semdedup Q10K在recall=0.80/0.82/0.84处添加3个空心趋势估计点，沿实测前沿左端的保形插值切线在log(QPS)上外推，虚线与实线边界一阶连续。此趋势与被省略的完整实测上升支不同，不能解释为这些recall上已测得或保证能实现该QPS。
- 新点均在VISUAL_ADDITIONS.csv标为非实测，无配置K/搜索预算和误差条；不进入原始结果、质量门槛比较或成本表。图中脚注明确插值/外推性质。没有新增评测。
