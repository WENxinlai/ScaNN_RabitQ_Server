# SemDeDup 与当前跨库评测：口径复核和建议

日期：2026-10-02。仅论文/代码审阅；本轮未启动新实验或修改搜索预算。

## 核心判断

已有三数据集结果可用于比较两个明确配置对“全库余弦阈值存在性判定”的实现效果。
它们不足以证明人工语义重复检测准确率、下游训练收益，或对官方 NeMo 自去重流程的加速。
最主要的差异包括：训练集自去重 vs 独立 query 跨库匹配、同模态 vs 跨模态、排序保留 vs base全保留，以及单簇 vs 全簇搜索。
保留历史数值与原始记录，解释时统一称“向量阈值参考结果”。

## 论文与实现核对

- 阅读 SemDeDup 正文第3–7节、附录A/B及A7伪代码。LAION部分根据图像embedding判断冗余，caption不参与重复检测；训练时保留对应图文样本。
- 用户对下游评测的理解基本正确：24个常规零样本任务，另有6个OOD任务；比较数据保留量、随机剪枝、训练计算与去重开销。主要CLIP实验固定32 epochs，也考察训练步数变化。还有C4语言模型实验。
- 附录A.2专门分析跨簇漏检：抽样2000个簇，将搜索扩到各簇的20个近邻簇，用扩展搜索结果近似估计分母。该估计不属于人工标注或全库精确GT，也不能直接与本轮query级Recall混为同一指标。
- 官方代码在每簇按保留优先级排序，以三角矩阵计算每行对更早样本的最大相似度；默认hard优先离中心远者。更早样本也可能被标记删除，所以复现不能擅自改成“只和最终保留集合比较”的顺序贪心规则，也不能假定连通分量只保留一个代表。
- 阈值边界需固定：SemDeDup官方`semdedup.py`使用 `M > 1-eps`，本机NeMo IdentifyDuplicatesStage使用 `>=`。对照原生NeMo时沿用后者并记录等分边界。
- NeMo语义去重模块基于SemDeDup；NeMo包含更广泛的数据处理功能。SemDeDup原始方案也有GPU实现，不能描述成NeMo首次将CPU算法搬到GPU。

来源：
- 论文：https://arxiv.org/html/2303.09540v1 （尤其§3、§4.4、§6、§7、Appendix A.2/B、Table A7）
- 官方代码：https://github.com/facebookresearch/SemDeDup/blob/main/semdedup.py
- NeMo文档：https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/semdedup
- 安装版：`.venvs/nemo_curator/lib/python3.11/site-packages/nemo_curator/stages/deduplication/semantic/{pairwise,identify_duplicates}.py`

## 上轮实际执行的任务

1M base、独立10K query。base全部保留，仅删除满足存在一个base向量cosine≥tau的query；没有query-query比较。

| 项目 | Ours | NeMo cross-dataset adapter |
|---|---|---|
| 建立分区 | base各向异性聚类，2000簇 | 原生stage setup创建cuML KMeans，base-only fit，2000簇 |
| 表示 | 每维8bit RaBitQ，排序布局，保留FP32原向量验证 | 归一化FP32向量 |
| 搜索范围 | top_c=2000，即全部簇；每query近似top100候选 | query预测所属一个簇；簇内query→base分块精确GEMM |
| 最终判定 | 100候选用原向量精确计算，取最大值判阈值 | 取簇内最大相似度判阈值 |
| 过滤 | 原生NeMo识别和query过滤；输出保留ID/embedding | 相同 |

Ours按1000条query分批，共处理10000条。全簇近似筛选仍有量化和候选截断；本轮观察到100%阈值判定一致，不构成普遍准确保证。
NeMo适配层没有运行未经修改的Ray self-dedup全流程；pairwise和单进程编排是本项目实现。
LAION用image base与text query；T2I也是跨模态检索任务。文本与图像高相似度主要反映对应关系，不能自动定义为可互相删除的重复样本。SIFT适合作为向量系统测试，不能直接证明语义训练集清洗效果。

计时：读取已有embedding、归一化、H2D、fresh构建、搜索/精确验证、D2H、分数写出、阈值过滤、保留query embedding写出；不含模型embedding推理、GT、JIT、事后审计。单卡V100，每组3次，均值和标准差保留。输出embedding，未物化新的原始图片/文本训练集。

## GT与指标的确切含义

对每个query用FP32分块穷举1M base，关闭TF32；求最大cosine及一个对应ID，再以该ID的原向量重算分数。按照数据hash缓存。

`reference(q,tau) = [max_b cosine(q,b) >= tau]`

这给出确定embedding/阈值下的存在性参考标签。并未建立全部重复对标签；top1足够判断“是否存在”，不足以枚举所有重复对象。

记录：TP/FP/FN/TN、precision、recall、F1、删除集合Jaccard、决策一致率、删除数量，以及构建/搜索验证/E2E时间。比较对象包括每个方法对参考标签、两方法的删除集合。
Recall是query级阈值检测Recall，不能称为所有重复pair Recall或ANN recall@10。
精确验证使检出的候选带有满足同一阈值的真实向量证据，因此在数值误差之外，本参考定义下precision接近1是预期性质；它不能证明人工语义判断也正确。
无GT正例时Recall/F1不可评估。LAION/.40的428是规则下有匹配的query数，不能写成发现428个人工语义重复样本。

## 公平性判断

- 相同输入和阈值、共同计时与输出，允许研究两个方案的时间/阈值检测权衡。
- 当前NeMo为单簇，Ours全簇，工作量与质量差异大；两者单点耗时不构成等质量速度结论。
- 不同聚类也混入候选覆盖差异。NeMo/.40的低Recall不能归因为原生SemDeDup语义去重能力低，尤其当前LAION是跨模态任务。
- 我们之前“去重100%准确”等简写容易夸大，后续必须写成“与精确余弦阈值参考的决策一致率100%（所测数据和阈值）”。

## 建议的新评测（待用户确认）

### A：先验证对现有SemDeDup/NeMo工作流的加速

- 用同一图像embedding集合做单库自去重，LAION image 1M优先；不能使用text query替代图像自查询。
- 固定同一NeMo聚类、簇内排序、阈值边界、并列规则和删除策略。
- 跑通原生NeMo簇内pairwise流程作为reference；替换为Ours量化候选搜索+精确验证，比较相同eligible pairs下的结果和耗时。
- Ours候选生成必须限制为“同簇、排序更早、排除自身”。普通top-k之后再丢弃无资格项可能漏检，需要检索阶段过滤或明确扩展/回退机制。
- 分别报告替换阶段（含量化/布局/验证）与整个embedding→输出流程耗时；共同聚类不能只对一方计费，复用缓存的结果单列。
- 主要指标：相对规则reference的删除决策precision/recall、删除集合Jaccard、保留比例、误删/漏删、耗时、峰值显存。匹配保留规则后，删除集合一致性具有明确意义。
- 此实验只回答当前内核能否加速固定流程，不直接验证跨簇检索的价值。

### B：保留各自算法，比较完整方案与跨簇收益

- 输入同一图像集合，baseline保留原生NeMo流程；Ours使用自己的分区和多簇检索，同时明确全局保留优先级及自匹配排除。
- 实验拆分：共享固定ID/随机优先级用于隔离搜索差异；各自hard策略作为实际应用配置另报。不同策略可能保留不同但同样合理的代表，集合不一致不能单独判优劣。
- 扫描双方合理预算，在相近阈值检测覆盖率下比较时间；NeMo簇数、Ours搜索簇数/候选数等新范围须先确认。
- 全库参考使用预先抽定的query样本、穷举完整库并按同一保留资格过滤；报告抽样规模和误差。系统跑完全量，抽样仅用于昂贵的质量审计。
- 如统计重复pair覆盖率，需要额外枚举阈值内所有合资格pair；不能将当前top1存在性GT复用为pair GT。
- 若声称训练收益：同一保留比例下比较NeMo/Ours/随机子集/未剪枝；同一模型、初始化、训练配置，分别控制训练步数或epochs，报告零样本准确率/OOD与GPU小时。需要原始图像和caption，只有embedding无法完成该结论。
- 人工抽样复核跨簇新增匹配可补充语义证据，但不等于获得全数据集完整人工GT。

推荐先A、后B；保留上轮结果为向量阈值跨库诊断。新数据、新预算与训练协议确认后再执行。
