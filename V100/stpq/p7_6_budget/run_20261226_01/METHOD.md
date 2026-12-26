# 两级字节预算下的三段切分

## 输入和边界

给定归一化 FP32 底库、原生 cuVS 分区、非零行到原始 ID 的映射、残差未中心化二阶矩 PCA、硬件表、目标批量、召回目标、合法查询参数域和正整数字节上限 B0 ≤ Bmax。返回一个切分或拒选。只在建库时执行。生产查询保持外部给定的 C、R 和 local_k。评测网格的最快点只表示给定查询集上的性能边界。

同一请求的两层共享一组 P7.5 训练折参数。DBpedia 留出折 E2 阈值 0.90，其他折 0.95。D 阈值 0.00025，ε=0。三个 LAION 划分同折。参数由调用方传入，选择器不按数据集名称分支。单一部署参数可用原全折拟合的 0.95，但本表验证的是留一折规则，未单独验证该单一参数在新域的表现。PARAMETERS.json 保留 P7 的合成 M1/CF 误差常数和 V100 硬件模型。更换硬件需重做无标签标定。B0 为已核实的个体模式常驻字节，Bmax=6×B0 整除 5。外部直接提供两档字节数即可。

## 决策

```
create empty request-local state
for cap in unique_sorted(B0, Bmax):
    enumerate positive 32D multiples h,m,t with h+m+t=D, h<=256
    filter by V5G support and complete resident bytes <= cap
    if empty: continue
    lazily draw 128 base IDs and compute exact GT once
    reset window history, replay shortlist and within-cap normalization
    for (width_count,Cmax) in [(3,256),(5,256),(all,256),(all,512),(all,1024),(all,2000)]:
        retain nearest widths to E2 crossing, smaller width wins ties
        for each width retain minimum distortion and cheapest qualifying bytes
        skip repeated shortlist and Cmax within this tier
        get exact local and global coverage by width, C and R
        predict rerank loss and cost using P7.5
        if uncertain and coverage permits: rank a shortlist
        if shortlist exists: use its replayed final hits for this visit
        minimize worst relative target cost among common feasible splits
        if feasible: return split
return REJECT
```

伪查询按 seed 100 先无放回取 512 个非零行，再用前 128 个。分块 FP32 穷举排除自身，保留重复项，以第 10 和 11 名的分差估计精排风险。对每个前段计算平方谱能量 E2，前段中心取达到阈值的最小 h，无交点取最大合法 h。中尾失真 E 为相应段谱质量乘段宽误差系数之和，D 为 E 除以谱总质量。候选保留满足 D 上限的最低字节点及最小 D 点。以条件覆盖 S 减去所有伪查询 erfc(gap / sqrt(4E/d)) 的均值除以 20 作为预测，S 的分母为全库真 Top10。精排风险是代理量。无解或赢家最小余量不超过 0.005 且有切分的 S 能覆盖全部目标时，对每目标至多选三个切分。按成本、质量余量、较省空间三个方向选取。使用真实 V5G 在候选 ID 并集编码和精排，以回放结果判定。回放名单在当前层扩窗期间保留。

对每一目标先取每个切分最快的预测可行整数点，成本平局依次按 C 和 R 升序。目标分母取该目标所有可行切分最低代价。仅在同时覆盖全部目标的切分中最小化各目标最大相对代价，平局优先常驻字节少，再按 h、m 升序。模型和求解直接调用冻结的 rules.py。码字位宽为 4+(12h+4m)/d，实际字节另含尺度、偏置、变换、聚类中心、ID、零向量处理、offsets 等。核验采用实际张量存储。

## 复用与回退

缓存外层身份是本次请求的底库、分区、PCA、投影精度、伪查询 ID 和布局，调用结束释放。路由在每个 Cmax 下检查实际有序簇前缀。相同投影宽度下复用旧局部候选，只追加新宽度和簇，遇到并列重排或旧投影变动便丢弃相应缓存。扩大投影宽度时恢复原 32768 行分块和完整宽度，避免 GEMM 形状差异。每个宽度独立 β，原始 ID 排自身，每簇取 Top-L，再按分数及原始 ID 合并。精排复用键要求切分与各档候选 ID、分数张量身份相同。候选扩张时按原并集重编码，保持原行为。正式建库只全库编码一次，不复用校准的头段。线上无校准状态。

最坏两层各六次访问，每次最多八个宽度，每个宽度最多两套切分进入估计，每层最多三个切分乘目标数进入回放名单。一次全库 GT，最多探测 2000 簇。即使拒选也有实际计算开销。OOM、设备争用、哈希错误与预测拒选分别处理，异常抛出并保留日志。运行中断按划分和已封存试次恢复。候选开关为 adapter.candidate 的 version='V2'，回退用 version='V0'。两者均依赖原 V5G 二进制、P7 上下文及原 cuVS 接口。
