# 一套索引、多个召回目标

## 输入与输出

输入是已归一化底库、原生 cuVS 分区、残差未中心化二阶矩特征分解、可用字节数、批量、局部保留数、合法 C/R 和目标集合。输出为一套 h/m/t 切分及每目标 C/R，或者拒选。部署不需要先构建 cuVS，预算按整数给定。C 是探测簇数，R 是精排候选数。

## 离线可预计算

1. 每 32 维宽度生成独立标准高斯样本，使用真实 M1 / CF 编码及解码测量误差能量比。各向同性高斯在正交旋转下分布不变。
2. V100 上对合成索引做 72 个无标签微基准。用非负最小二乘拟合端到端时间，特征依次为常数、批量乘维度平方、批量乘路由工作量、簇请求、扫描乘头宽、扫描乘局部宽、局部列表长度、合并、8-bit 与 4-bit 精排、复用折扣后的扫描。成本表与 GPU 和查询实现相关，换卡或改变查询实现须重新标定。模型预测只用于比较，不折算为实测吞吐。

## 每次建库

```
enumerate positive 32-D splits with h ≤ 256 and resident_bytes ≤ cap
sample 256 nonzero base rows without replacement, seed 100
compute exact cosine Top11 excluding self (Top10 labels, 11th for margin)
for Cmax in 256, 512, 1024, 2000:
    route and compute shared 32-D prefixes up to the largest legal h
    for each h, C, R:
        compute routed, local and merged Top10 coverage
    predict post-rerank survival and cost for every feasible split and point
    shortlist estimated fastest, largest margin and cheaper-storage neighbor per target
    replay shortlisted unions using V5G and the CUDA reranker
    if one replayed index can cover every target: break
return minimax choice over verified points or reject
```

首次形成非空短名单后固定切分集合，扩展 C 时重新扫描、回放并计费。没有穷举所有切分的真实精排。每个目标先找短名单内最快预计达标点。每个单索引以各目标对应最短耗时与上述最优耗时之比的最大值计分，平局优先少字节，再按 h、m 排序。同索引内平局取更小 C、R。正式索引只全库编码一次。校准中临时编码的候选并集不常驻。

## 代理与失效条件

谱能量 E 乘以各段标定误差系数后求和得到重构误差代理。假设打分噪声独立各向同性，以方差 2E/D 的高斯近似计算第 10、11 名换位概率，均值除以 10 并从候选覆盖率扣除，截至合法范围。它忽略近邻相关性、多名同时越界及路由分布偏移，故最终用回放。该模型没有跨集训练参数，所有划分遵循同一规则。留出检查使用互斥底库 ID，不能视为外部新域验证。

## 在线

使用冻结变换、FP16 头段、按字节中段、低半字节优先的尾段、FP32 scale 和部署偏置。固定参数走已有 CUDA 路由、扫描、合并、精排和原始 ID 恢复。没有在线校准或 FP32 底库精排。
