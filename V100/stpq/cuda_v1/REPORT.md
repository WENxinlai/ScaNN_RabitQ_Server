# Decoupled-STPQ CUDA v1：固定分区端到端验证

## 实验目的与范围

验证离线质量达标的短维粗排＋8-bit尾码精排，能否在实际V100上超过全维FP16查询。全部实现位于 `baseline/stpq/`，没有修改根目录生产代码。SIFT/GIST/LAION分别固定Dhead/R=64/128、160/64、256/128；每簇保留16、32或R。统一FP32内积选簇、cosine GT、top_c=16/24/32/48/64/96/128。

GPU4独立进程串行。每配置正反顺序各预热2次＋3×3平均wall-clock同步计时；下表聚合两轮共18次调用。计入FP32 query到GPU输出的全部预处理、路由、动态分配、扫描、归并与精排。索引准备、IO、传输、GT、JIT排除，准备成本单列。全部280条正/反序记录保存在各数据集POINTS.csv；140个聚合点保存在ALL_POINTS.csv。

## 目标Recall下最快实测配置

按达标要求选择本网格最快实测点，不插值，也不声称各点Recall完全相等。

| 数据集 / batch | 方法 | top_c | Recall@10 | QPS | 相对FP16 |
|---|---|---:|---:|---:|---:|
| SIFT / 1000 | FP16 (no quantization) | 32 | 95.040% | 947,598 | 1.000× |
| SIFT / 1000 | RaBitQ 8-bit | 48 | 96.700% | 740,063 | 0.781× |
| SIFT / 1000 | Decoupled-STPQ, local16 | 48 | 96.650% | 713,244 | 0.753× |
| SIFT / 10000 | FP16 (no quantization) | 32 | 95.574% | 2,037,242 | 1.000× |
| SIFT / 10000 | RaBitQ 8-bit | 32 | 95.143% | 1,772,790 | 0.870× |
| SIFT / 10000 | Decoupled-STPQ, local16 | 32 | 95.013% | 1,452,796 | 0.713× |
| GIST / 1000 | FP16 (no quantization) | 64 | 91.910% | 40,371 | 1.000× |
| GIST / 1000 | RaBitQ 8-bit | 64 | 91.230% | 31,673 | 0.785× |
| GIST / 1000 | Decoupled-STPQ, local16 | 64 | 91.690% | 290,170 | 7.188× |
| LAION / 448 | FP16 (no quantization) | 32 | 95.491% | 126,908 | 1.000× |
| LAION / 448 | RaBitQ 8-bit | 32 | 95.469% | 98,045 | 0.773× |
| LAION / 448 | Decoupled-STPQ, local32 | 48 | 95.893% | 186,846 | 1.472× |

## 数值与质量检查

小规模边界（空簇、短簇、不完整query tile、所有LOCAL_K）通过；所有数据集top_c32/48/64的9组CUDA最终Recall均与独立PyTorch参考一致。LOCAL_K=R复现v2历史质量。具体最终ID集合、粗排候选集合一致率保留于各QUALITY.json；FP32累加次序会使极少量粗排边界候选不同，不能宣称每个中间量逐位一致。

LOCAL_K=16/32是有损局部截断，不等同于精确全局Top-R；质量对照保留localR。SIFT使用10000条独立query，GIST1000条，LAION448条独立image query。LAION不是此前text→image OOD测试。

## 常驻存储与准备成本

| 数据集 | 表示 | 常驻MiB | FP16/当前存储 | 准备秒（单次） |
|---|---|---:|---:|---:|
| SIFT | fp16 | 248.94 | 1.000× | 0.003 |
| SIFT | rabitq | 130.72 | 1.904× | 0.598 |
| SIFT | decoupled | 191.78 | 1.298× | 0.240 |
| GIST | fp16 | 1842.20 | 1.000× | 0.126 |
| GIST | rabitq | 932.25 | 1.976× | 0.751 |
| GIST | decoupled | 1130.46 | 1.630× | 0.544 |
| LAION | fp16 | 984.29 | 1.000× | 0.012 |
| LAION | rabitq | 500.32 | 1.967× | 0.513 |
| LAION | decoupled | 756.41 | 1.301× | 0.579 |

常驻量按查询必要张量实际字节求和，含编码/向量、中心、原始ID、offset、旋转矩阵、校正或group scales；不包含共同输入、诊断副本、query、临时空间及内存池。所有方法都长期保留FP32中心以统一路由。准备时间从已在GPU的输入/分区开始，分别生成表示/布局；STPQ包含PCA。这里只观察一次，不能当作三次完整fresh-build结论，也不含已缓存分区的训练时间。

## 实现与成本解释

Stage1：一个64线程block处理一个簇的一组32条query，16条候选一块，沿head维度每64维加载；FP16 WMMA、FP32累加，每条query维护LOCAL_K个分数/ID。Stage1输出后，使用有序分数/ID键和GPU topk归并全局R。Stage2每query四个warp，对R个候选读取int8尾码与half scale，恢复为half再做FP32尾部内积，加上粗排分数，输出Top10。

减少维度同时增加了局部Top-R候选维护和全局归并工作。阶段图单独采集CUDA event，不代替正式QPS。编译资源记录显示local16/32/64/128分别使用93/124/254/255寄存器，local128另有192字节栈；较大局部候选数会带来更高的选择/寄存器成本。资源记录支持优化方向，尚不等同硬件性能计数器的因果结论。

基线FP16/RaBitQ复用现有已接纳scan：SIFT小v9、大v8；LAIONv6q32。GIST通过STPQ目录内独立副本放宽维度到960，使用90KiB共享内存，尚未针对GIST调优。RaBitQ按32768向量外层块准备以限制临时显存；保持8-bit、128候选t、原生旋转和校正。查询路由统一FP32，不能直接复用旧五方法曲线数值。

## 文件与复现

- 实现：`baseline/stpq/build_decoupled.py`、`decoupled.py`、`decoupled_stage1.cu`、`tail8_rerank.cu`。
- 基线：`baseline/stpq/baselines_cuda.py`及两个960维隔离扩展。
- 入口：`baseline/stpq/bench_decoupled.py --dataset SIFT/GIST/LAION`；后台串行：`run_cuda_v1.py`。
- 协议：`baseline/stpq/CUDA_V1_PROTOCOL.md`；环境TCR，GPU4 V100，CUDA arch7.0。
- 缓存：`.cache/stpq/cuda_v1/{dataset}/decoupled.pt`；固定数据/分区来源见各MANIFEST。缓存/数据不上传Git。
- 图：`QPS_RECALL.png`、`INDEX_STORAGE.png`、`STAGE_BREAKDOWN.png`。
- 正式性能通过与否以本表为准；离线Go、维度比和内存压缩均不能替代端到端加速结论。

## 本轮结论与适用范围

SIFT两个batch未达到超过FP16的性能目标，最快达标配置分别为FP16吞吐的0.753×、0.713×。GIST达到7.188×，LAION同模态达到1.472×。这支持继续研究高维同模态场景；当前实现尚不能作为三个数据集通用的加速替代。GIST倍数针对本轮960维工程扩展基线，不能直接解释为PCA降维本身的独立收益。

LAION的达标最快点使用local32/top_c48，Recall95.893%；FP16最快达标点为top_c32、95.491%。相同top_c48时，FP16为96.942%，局部截断后的STPQ下降约1.049个百分点。SIFT batch10000的local16/top_c32相对同预算FP16下降0.561个百分点。它们通过本轮目标Recall门槛，但不能声称保留了v2的无截断质量。GIST local16/top_c64相对FP16下降0.220个百分点。

### 保留完整局部候选的质量对照

下表仅选择LOCAL_K=R路径；每簇保留R足以得到所访问簇内的全局Top-R粗排候选，仍受到降维粗排和尾码量化影响。

| 数据集 / batch | LOCAL_K | top_c | Recall@10 | QPS | 相对达标FP16 |
|---|---:|---:|---:|---:|---:|
| SIFT / 1000 | 128 | 32 | 95.400% | 129,778 | 0.137× |
| SIFT / 10000 | 128 | 32 | 95.935% | 210,178 | 0.103× |
| GIST / 1000 | 64 | 64 | 91.810% | 131,464 | 3.256× |
| LAION / 448 | 128 | 32 | 95.357% | 62,104 | 0.489× |

### 耗时解释及下一步

在top_c64/local16的独立event诊断中，SIFT两个batch的尾部精排约占事件总时长12%，GIST约7%，LAION约6%；先前“Stage2开销<5%”的假设未得到普遍支持。SIFT维度仅128，粗排减维节省较小，而维护16/32/128个局部候选、全局归并与第二次精排均有额外成本。优先优化局部候选选择与归并；随后对GIST比较合理调优的全维FP16基线，分离维度缩减与kernel资源组织的收益。以上为下一阶段建议，本轮未增加性能网格。

### 复核与边界修复

6个正反序差异超过5%的初始配置另做同卡反序复核，结果在RECHECK_POINTS.csv。SIFT的3个点仍存在波动（batch1000的FP16/top_c16、RaBitQ/top_c16/64），均未用于目标Recall比较的最佳点。主图统一使用正式正反序平均，不替换为复核最快值。

GIST有67条样本残差为零；原RaBitQ会产生无限校正系数。本轮在隔离适配器中将这些向量的残差贡献设为零，精确返回中心得分，并重新完成GIST正式测量和数值核验。旧结果仅保留在attempts/GIST_before_zero_residual_fix，不进入汇总。各数据集BASELINE_OUTPUT_AUDIT.json记录4条query对完整候选集合的FP16/RaBitQ结果核验。

归档时将原融合量化算子原样提取到baseline/stpq/rabitq_quantization.py/.cu，消除对其他未提交开发文件的依赖。QUANTIZER_EXTRACTION_AUDIT.json确认128/512/960维候选评分、编码、校正量和范数逐位一致；正式查询kernel不变。原MANIFEST保留测量时源码哈希，FINAL_AUDIT记录归档后源码哈希及生产代码保护检查。
