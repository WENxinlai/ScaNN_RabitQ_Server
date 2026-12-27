# P8 实验入口与复现方法

代码位于 `baseline/stpq/p8_system/`。训练、构建与计时均使用 engine.build，默认 F。Q 回退到原生分区与 P7.6，P75 回退到原生分区与 P7.5 单级 B。另有 N 原生 individual。S 固定 Q 已锁宽度并在 F 的分区及 PCA 上重新编码。S 和 F 的参数完全相同时共用同一份索引。生产入口保持原样。

## 运行

完整复现实验需保留服务器上的数据清单、P7.6 依赖与 TCR、cuvs_env 两个环境。新运行请使用未占用的 run ID。相同 ID 续跑，已完成的阶段使用 UUID、done 和内容摘要校验。只重画本次图表不读数据缓存。

```bash
cd /home/lwx
P8_RUN=run_20261226_02 bash baseline/stpq/p8_system/run.sh all
bash baseline/stpq/p8_system/run.sh redraw
```

首轮 freeze 在 8a07a459 生成实验锁。后续用 repeat 检查提交祖先和依赖哈希并在新目录重新登记同一协议。预检和建库进程的文件读权限钩子限制数组输入。原始 DBpedia 按底库行号分块取值，其余读取既有归一化数组。LAION ANN 保留历史精度，原始序列去重单独从源文件归一化。GIST 的零向量从聚类剔除并在查询合并。原始 ID 指各归档底库划分的行号，经非零映射和簇序映射恢复。

## 从零建库

1. N 使用 cuVS 8-bit IVF-RaBitQ individual。Q 的分区调用 P6 的 partition.cu。K=2000，20 轮，seed 137，最多 512000 样本，balanced L2Expanded。N 用原生全构建计时，曲线用原生导出的第一份有效分区重构 individual，并对基底样本做 Top10 往返测试。Q 的正式建库同样从零训练。依照确认后的复用规则，Q 查询比较固定到 P7.6 的原始分区，重新编码及同期复测。三者标签分别存证。
2. F 使用提交 1080895c 的 baseline/spherical_cuda_p3b/trainer.py 的 fit，沿用 P2-3 调用方式。以 seed 100 的 CPU randperm 取 2000 个有效初始中心。训练用全部非零样本，固定 20 轮，批块 8192。api.py 的 b3_dual_stream_overlap 调用 ops.cu 的 FP16 输入、FP32 累加 GEMM 和 argmax。更新归约后做 L2 归一化，空簇及零均值保留旧中心。重新对全库分配并生成 CSR。为兼容原查询，丢弃非稳定顺序，再按标签稳定排列，两个布局步骤均计入。等量诊断只缩减训练样本到 512K，最终仍全库分配。双流的 GEMM 与 argmax 时间不能相加。这里只能比较完整实现和训练协议，无法单独识别算法收益。
3. 用当前分区重新抽非零底库 100K 条，NumPy seed 100。在 FP64 中拟合残差未中心化二阶矩，eigh 降序主轴转回 FP32。每个分区保留实际标签、中心、谱和投影矩阵用于计时外复核。原始向量和旧分区的投影结果均不会成为在线精排输入。

## V2 与 V5G

```text
for cap in unique(B0, floor(6 B0 / 5)):
    create aligned positive (h,m,t) under the resident byte limit
    compute E2 and normalized M1/CF distortion on the current spectrum
    try windows (3,256), (5,256), (8,256), (8,512), (8,1024), (8,2000)
    share query IDs, exact GT and compatible prefix statistics within this build
    replay candidate unions when the inherited model requests verification
    if one split predicts all targets: return that split
return REJECT
```

B0 是外部字节预算。切分为正的 32 倍数，h 不超过 256。E2 是前 h 个特征值平方和占比，选最接近阈值中心的多个 h。每个 h 比较归一化失真达标的最小内存点和最低失真点。沿用 P7.5 训练折中的模型参数，LAION 三划分同折。已登记的 E2 阈值为 0.90 或 0.95，失真上限 0.00025，容忍度 0。按折文件加载，模型不按数据集名打分。硬件表、误差标定常数和通用系数在 MODEL.json。未在球面数据上重新训练。

P7.6 selector.Request 从非零底库抽 128 条伪查询，seed 100，在所有截断前按原始 ID 排自身。FP32 全库精确 Top10，关闭 TF32。以局部 Top-L 和全局 Top-R 的保留率扣除基于相邻分差的模型损失，近边界或无解但仍有候选时按原规则做有限回放。对候选取各目标最低预测代价，用相对最佳代价的最坏值最小化，平局依次比较字节、代价和切分。Tier 2 重算整个放宽域。C/R 用于估计，正式选择只输出切分。预注册风险标志只旁路记录，强制扩预算诊断不改变选择。

P7 encode 调用 P6 的分段参数生成和 V5G Gather，保留 [16,8,4]。中段 M1 仅用最大绝对值且拟合尺度，尾段 CF 用九个粗点和至多四个细点。P11 以 FP32 选码并计算偏置，保持原存储精度。只全库编码一次，禁用校准头段直接复用。验证时按状态恢复后重建索引并核对各张量哈希。查询调用 P4 api.search 的 FP16 头段 WMMA 路径，FP32 累加，依次为查询变换、L2 路由、列表调度、局部 Top-L、合并和精排、ID 恢复及零向量处理。静态指令核查支持该执行路径，未采集 Tensor Core 活跃率。

## 统计与重放限制

首轮有效 F 固定为主表实例。先锁定七个划分和每轮切分，再由另一进程开启精确真值和正式查询。回放状态在 .cache/stpq/p8_system 下，详见 STATES.csv、CACHE_FILES.csv 和各划分 NATIVE.json。标签配合非零映射及稳定排序可还原 CSR。跨主机只凭哈希无法恢复向量或状态。压缩查询额外峰值记录 PyTorch 的分配增量，不能覆盖原生库全部 scratch。建库峰值另用进程 NVML 采样，10 ms 间隔可能漏短峰值。分项诊断与正式秒数分开。

所有工作点按整数命中数验收。曲线选择最快达标点后另测，完整 1K 或 10K 批量，同卡两次预热加三次同步 wall-clock，正反各五轮。QPS 为批量除以十时段均值的中位数。速度区间按五个正反轮次成块重采样，Recall 差按查询配对，建库比按五轮重采样。均为 2000 次、seed 100、百分位区间。配对时若两方法映射到同一物理工作点，比值恒为 1，不能当作两组独立样本。离线选点与复测均用相同测试批，小样本区间不代表新域泛化。

重建先用已知工作点及同 R 的相邻 C。没有覆盖全部目标的单索引、任一目标未达或任一路低于当前参考的 95% 时补齐剩余网格。参考为同分区小池内各目标相对最快点的最差比值最大的单一索引，平局取字节更少、切分更小者。只有吞吐两边都达到同一目标才计算保持率。未补全的邻域不能证明整个网格的边界。无论选点或切分是否变化，统计均保留全部尝试。

## 跨集去重

固定 S，不做 Q 内互查。以不相交的源 ID 排除自身。Cohere 在独立验证集上选参数，LAION 原顺序使用测试集观测前沿。用 FP32 全库最大余弦和闭区间阈值定义真值，双方取 Top10 后统一用 GPU FP32 原向量复核。冷测从主存中已准备的 embedding 开始，含传输、归一化、建库、获取候选、复核、标记和保留 ID 回传。热测从主存查询开始，复用索引与原向量。三批累计按 100、1000、8900 个不同查询直接计时。读盘、生成 embedding、计算真值、调参均排除。精度分母为预测重复数，重复召回分母为真实重复数。空分母为未定义。逐次 Wilson 区间见 DEDUP_TIMINGS.csv。报告对同一请求要求五轮均达标才配对，配对比为各轮 N 秒数除以 F 秒数的中位数。重复阈值下重用完全相同的工作点。该任务检验指定余弦规则，不推断人工语义标签。
