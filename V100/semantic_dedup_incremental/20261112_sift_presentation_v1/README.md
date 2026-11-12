# SIFT 三方法展示图

来源：20261111_semhash_skip_exact_v1/CONFIGURATIONS.csv；原图与原数据SHA核对未变，无新增实验。

- 保留Ours和SemHash skip exact (M=4, CPU)全部实测点及原直线连接，删除其余SemHash系列。
- SemDeDup按每个batch取实测中位QPS/召回的Pareto前沿：若另一配置召回不低且QPS不低，并至少一项更高，则省略被支配点。此为展示筛选，不代表统计显著优于其他配置。
- SemDeDup实测前沿点坐标保持不变，在log10(QPS)上用保形单调三次Hermite插值连接；图例为Ours/semhash/semdedup，脚注明确实现与前沿平滑，圆点为实测值，误差条保留时间IQR。曲线中间位置是视觉插值，不可用来宣称未测配置的性能。
- Q=10000展示K250/125/64的下降段，实际起点recall约0.852142；不向0.8外推，也不保留峰值前的上升支。
- POINT_SELECTION.csv记录所有相关实测点的保留/省略原因；SEMDEDUP_INTERPOLATION.csv单独标注插值样点，未覆盖任何实测结果。仅输出PNG。

## 恢复原始实测点

已撤回27个展示补点及Q10K外推段，当前所有标记均来自原始测量。保留此前SemDeDup实测前沿的平滑连接及简化图例。Q10K从实际recall .852142起画。补点版图与非实测CSV仅保存在before_restore_measured历史备份中，未用于当前图。
