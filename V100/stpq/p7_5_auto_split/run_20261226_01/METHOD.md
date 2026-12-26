# P7.5 · 只在建库时确定三段长度

输入为归一化底库、原生分区和残差二阶矩 PCA、允许常驻字节、目标批量及各召回目标、合法 C/R/L。输出为一个切分，允许拒选。部署不保留伪查询、近邻或评分表。查询仍需另行指定 C/R。

## 无标签预计算

P7 在 V100 上对独立高斯样本做 V5G 真实编解码，记录每种段长的 M1 和 CF 平方误差能量比，约 0.214 秒。72 个合成负载拟合非负成本权重约 60.86 秒。硬件或查询内核更换后需重标。这里复用 PARAMETERS.json。冻结 32D 正分段、h≤256、M1/CF/P11、FP16 头段、真实打包和 Gather 写入。GIST 严格 ID，保留原始零向量与总偏置语义。

## 规则

1. 前缀和计算 E2 与 D。E2 为头段平方谱占比，D 为中尾段谱质量分别乘段长误差系数后的和除以谱总质量。FP16 舍入仅作独立诊断。按真实字节过滤，最低误差和最省字节各留一套。只在预测域中应用 ε，性能验收使用实测。
2. A 要求 E2 达到阈值且 D 不超限，假设各切分扫描量相同，使用硬件表的统一负载近似做成本排序。无需底库抽样。固定 E2=0.95、D≤0.001、优先最低字节是另一个无拟合对照。
3. B 先按距达到阈值的最小合法 h 的距离取 3 个宽度。每个宽度允许 D 达标的最短切分和最小误差切分，没有达标切分时仍保留最小误差者。用 128 条底库伪查询在全库排自身求精确 Top11，以第 10、11 名间隔估计排序风险。前缀投影到本窗口最大 h，按 32D 累加，独立计算各 h 的头段偏置和局部 Top-L。上游共享扫描仍计算中间宽度。用路由、局部截断和全局截断后的真实覆盖扣除高斯分数间隔模型的预计损失。间隔模型忽略方向性及多个近邻同时换位，边界点用有限回放。
4. 同一目标的最低成本用于归一化。对固定切分取跨目标最坏相对时间 J。在容忍域内选实际字节最小者，再按 J、h、m 排序。C/R 只用于比较成本，平局优先小 C 再小 R。正式部署只全库编码入选切分一次。

```
for widths, Cmax in [(3,256),(5,256),(all,256),(all,512),(all,1024),(all,2000)]:
    skip repeated candidate sets at equal Cmax
    get coverage and estimated loss for each legal split and query budget
    if model is borderline or rejects while candidate coverage permits:
        freeze at most three replay shapes per goal on first trigger
        quantize each shortlisted candidate union and rerank
    if a fixed split can satisfy all goals in the verified search space:
        return minimum-memory split within (1+epsilon) of the minimum J
return REJECT
```

首次触发后回放池固定。扩窗未必能纠正第一次短名单遗漏。投影、扫描、回放、同步、CPU 决策全部计入校准。拟合阶段不重放所有形状，互斥样本基于间隔模型比较，不能将模型筛选通过当作实测通过。

## 训练和评价边界

各折从其他四集的底库抽样轨迹选择 E2、D 和 ε。LAION 三份算一集，均达标才计入集数。按两个预算集数、最坏预测保持率、低成本路线优先排序。全五集合并的部署版见 FOLDS.json 的 deployment，未作独立测试。轨迹在 C≤256 的共同范围做消融，真实选择允许扩大 C。独立评测器只在决策锁定后读取正式查询。固定索引扫参代表有限网格边界，不提供自动查询参数。重建保存中心、标签、PCA 和各索引张量哈希，重放时先验证原自动索引逐字段完全相同，额外编码归评价成本。哈希、分项检查、回放及论文测速不计入完整建库。
