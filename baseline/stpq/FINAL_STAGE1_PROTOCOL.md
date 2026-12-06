# 高维 ID 最终实验：阶段1协议（已确认）

日期：2026-12-06。用户确认“开始完成阶段1的实验，记得后台提交”。本协议网格已获授权；下载与离线评估使用独立session后台进程，可从已校验下载段和维度级质量检查点恢复。完成后先汇报，阶段2另行确认。

## 已确定的研究范围

- 默认分区为 GPU 球面 KMeans `spherical_f1`，后续附 frac=.5 建库对照。
- 主场景为高维同分布/同模态；取消 W4 路由校准，不再评测跨模态 T2I。
- 后续分区与端到端比较包含 `baseline/emeans_avq/partition.py` 的 E-means。
- 本轮仅阶段1离线定参；结果汇报、参数确认后进入分区基线与全链路实验。根目录生产文件不修改。
- 依据：`V100/partition_opt/t_sweep/REPORT.md`、`V100/stpq/cuda_v2/REPORT.md`。旧 CUDA v2 使用旧固定分区，其加速比不能直接当作新球面分区全链路结果。

## 数据来源与下载检查

来源实现：https://github.com/harsha-simhadri/big-ann-benchmarks/blob/main/benchmark/datasets.py

|数据|直接下载地址|读取的原始文件头(N,D)|Range检查|
|---|---|---|---|
|Cohere Wikipedia|https://comp21storage.z5.web.core.windows.net/wiki-cohere-35M/wikipedia_base.bin|35,000,000 × 768|HTTP206；总107,520,000,008字节|
|OpenAI-ArXiv|https://comp21storage.z5.web.core.windows.net/arxiv-openaiv2-2M/openai_base.bin|2,321,096 × 1536|HTTP206；总14,260,813,832字节|

预检读取各8字节头；正式截取1,030,000条源向量前缀，避免下载完整35M/2.32M，额外10K作为重复过滤余量。OpenAI-ArXiv为ada-002论文摘要嵌入，不标作C4。

Cohere标准test来自Simple Wikipedia，base来自English Wikipedia；本轮拟改为同一base语料重新划分，避免混用该标准query。两个数据集拟各取至少1.02M源向量，固定seed100打乱划为1M base、10K验证、10K测试。保存源行ID/划分种子/文件hash，检查ID交集与精确相同向量跨集重叠，若需补足则从后续源行补充并记录。不是整份35M库的全局随机样本，应明确记录前缀取样限制。所有分区及PCA训练只接触base。

本地按名称检索未找到这两份数据。/home剩余约5.3GiB，/tmp约3.1GiB；仅两份1M FP32底库共9,216,000,000字节（8.58GiB）。建议数据目录至少空闲30GiB用于源片段、归一化数据及后续布局缓存；正式下载前重新检查。未经用户授权不删除已有缓存/数据。持久数据和索引缓存不提交Git。

## 已确认网格

- 单张空闲V100、两个数据集独立进程串行；环境沿用TCR。
- 归一化FP32；精确cosine GT k10，关闭TF32，分块计算并抽样FP64核验。记录零范数、非有限值及重复行处理。
- `spherical_f1`：K2000、seed100、固定20轮、全量base训练，终止后一次全量内积分配及倒排整理；继承W1空簇规则。
- 复用STPQ残差PCA定义：base-only seed100抽100K残差，未中心化二阶矩的正交特征基；保留中心得分。FP16 head/query，FP32累加；signed8bit尾码[-127,127]，group32、FP16 scale。
- 768D：Dhead128/192/256/384；1536D：192/256/384/512；R64/128；LOCAL_K16/32；top_c32/48/64/96。
- 与同一分区、同一选簇集合的全维FP16扫描对比，统一精确GT。复用 `decoupled_feasibility.py` 的局部筛选/全局归并与 `decoupled_v2.py` 的8bit量化；原离线脚本默认4bit，不能直接沿用默认值。
- 每数据集验证集前1K/10K共128条质量记录（4×2×2×4×2）。delta=FP16 Recall−STPQ Recall，以绝对比例计，.003即0.3个百分点。
- 验证集各预算/两查询前缀均delta≤.003且D/Dhead≥2才标为通过；优先最大降维比，同Dhead优先小R、再小LOCAL_K。冻结选择后在测试前1K/10K、四档top_c验证，不据测试结果重新挑选。无配置通过则报告NO-GO，同时保留逐预算可行点。
- 必报Stage1 GT覆盖、最终Recall/delta、FP16基线Recall、实际扫描量、payload及完整必需索引字节、D/Dhead理论比。另列是否达到.95实际Recall；delta通过不保证绝对Recall达标。
- 离线耗时仅运行诊断，不称CUDA QPS或实际加速。单列分区/PCA/编码/布局准备时间，包含工作区及同步，排除IO、共同归一化、H2D、JIT、GT和质量审计；阶段1不作三次正式构建性能结论。

## 产物与下一步

`V100/e2e_final/stage1_new_datasets/` 保存来源/划分/输入审计、全部CSV、最优配置和Markdown报告。磁盘已于2026-12-06清理至32.26GiB可用，清理记录见结果目录DISK_CLEANUP.md/JSON；数据使用`.cache/e2e_final/stage1/`。完成后先汇报，等待确认所选参数再开展后续实验。E-means与其他外部基线不混入阶段1离线网格。

实现与恢复说明：`prepare_text_stage1.py`负责Range下载、归一化、独立划分及哈希；`final_stage1.py`复用现有trainer/local_scan/merge/rerank/quantize；`run_final_stage1.py`等待数据与空闲GPU并串行评估；`test_final_stage1.py`验证局部到全局候选、GT、零尾码、并列规则和防泄露。调用与状态见`FINAL_STAGE1_README.md`。常驻字节仅为该离线表示的必需张量模型，不混入临时解码为FP16的审计表示；实际CUDA静态缓存/布局额外成本留阶段2测量。
