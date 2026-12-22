# DEEP-256 数据与谱核查

## 结论

1. 论文链接的DEEP为256D，和此前ANN-Benchmarks DEEP-96不同。原始归档、各成员文件及本轮抽样均有SHA-256，旧结果未覆盖。
2. DEEP-256原始向量前25%/50%维度解释87.51%/97.08%中心化方差；诊断球面残差前25%维度解释79.89%。应分别判断原始谱与簇内残差谱，不能用前者直接保证STPQ粗筛质量。
3. 最近STPQ/P3的LAION是图像→图像：`img_emb_0.npy`前990448条base、后10000条query，512D；不是LAION-Text，也不是早期text→image OOD。谱样本仅来自base。
4. 本轮OpenAI对照是OpenAI-ArXiv，不是SAQ使用的DBpedia/OpenAI-3-large。因此这里只比较本项目数据的实测谱形，不宣称复现论文全部数据集或谱数值。
5. 按用户选择没有运行量化、Recall、RMSE或QPS，也没有据谱结果确定正式位宽模板。谱集中不等于在给定local_k/Top-R下召回必然合格。

## 数据源与样本

- DEEP-256：[CUHK GQR](https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html)，下载URL与原始文件哈希见SOURCE_INVENTORY.json。
- [SAQ官方数据说明](https://github.com/howarlii/SAQ/blob/main/data/README.md)与MRQ论文实验脚注均引用此数据页。来源一致不等于已证明论文作者实际文件逐字节相同：其文件哈希未公开核对。
- [SAQ PCA实现](https://github.com/howarlii/SAQ/blob/main/python/pca.py)对base训练全维Faiss PCA，并保存旋转后的逐维方差；本轮为100K base抽样FP64统计，非逐位复现该实现。
- 对每份底库只选seed=100的100K非零行。LAION image/DEEP96/OpenAI-ArXiv的source-vector输入已是历史归一化缓存；LAION text和DEEP256按原始文件值统计，再另列统一L2归一化版本。
- 每集重新建立本轮诊断性样本球面分区，K=2000/20轮/seed100，不复用或覆盖生产分区。五集使用相同规则；不是历史完整base分区，也不是native cuVS分区。FP32聚类归约可有微小顺序波动，具体中心/标签哈希已封存。
- 残差协方差为 E[rrᵀ]−E[r]E[r]ᵀ；残差二阶矩为E[rrᵀ]。两种谱独立列出，所有矩阵和特征值计算使用FP64，关闭TF32。

## 原始/输入向量中心化谱

| 数据集 | D | 前25%维度能量 | 前50%维度能量 | 达90%所需维数 |
|---|---:|---:|---:|---:|
| DEEP256 | 256 | 87.51% | 97.08% | 73 |
| DEEP96 | 96 | 58.80% | 80.50% | 65 |
| LAION_IMAGE | 512 | 68.34% | 84.56% | 316 |
| LAION_TEXT | 512 | 61.76% | 82.01% | 330 |
| OPENAI_ARXIV | 1536 | 87.63% | 96.92% | 444 |

## 统一归一化后的中心化谱

| 数据集 | D | 前25%维度能量 | 前50%维度能量 | 达90%所需维数 |
|---|---:|---:|---:|---:|
| DEEP256 | 256 | 87.50% | 97.08% | 73 |
| DEEP96 | 96 | 58.80% | 80.50% | 65 |
| LAION_IMAGE | 512 | 68.34% | 84.56% | 316 |
| LAION_TEXT | 512 | 61.76% | 82.01% | 330 |
| OPENAI_ARXIV | 1536 | 87.63% | 96.92% | 444 |

## 球面残差中心化谱

| 数据集 | D | 前25%维度能量 | 前50%维度能量 | 达90%所需维数 |
|---|---:|---:|---:|---:|
| DEEP256 | 256 | 79.89% | 95.07% | 94 |
| DEEP96 | 96 | 46.72% | 73.22% | 72 |
| LAION_IMAGE | 512 | 56.23% | 78.17% | 355 |
| LAION_TEXT | 512 | 51.71% | 76.89% | 357 |
| OPENAI_ARXIV | 1536 | 82.31% | 95.49% | 549 |

## 球面残差未中心化二阶矩谱

| 数据集 | D | 前25%维度能量 | 前50%维度能量 | 达90%所需维数 |
|---|---:|---:|---:|---:|
| DEEP256 | 256 | 80.66% | 95.30% | 92 |
| DEEP96 | 96 | 47.28% | 73.48% | 72 |
| LAION_IMAGE | 512 | 58.65% | 79.37% | 350 |
| LAION_TEXT | 512 | 54.67% | 78.30% | 351 |
| OPENAI_ARXIV | 1536 | 82.91% | 95.65% | 539 |

## 文件形状与范数

| 数据集 | base行数 | D | 有限性 | 零行 | 输入平均L2范数 |
|---|---:|---:|---|---:|---:|
| DEEP256 | 1000000 | 256 | PASS | 0 | 0.993964 |
| DEEP96 | 1000000 | 96 | PASS | 0 | 1.000000 |
| LAION_IMAGE | 990448 | 512 | PASS | 0 | 1.000000 |
| LAION_TEXT | 1000448 | 512 | PASS | 0 | 1.000001 |
| OPENAI_ARXIV | 1000000 | 1536 | PASS | 0 | 1.000000 |

归档成员（query/GT仅检查文件与形状，不用于谱拟合）：

- `deep1M/deep1M_query.fvecs`：1000 × 256，1028000 bytes。
- `deep1M/deep1M_base.fvecs`：1000000 × 256，1028000000 bytes。
- `deep1M/deep1M_groundtruth.lshbox`：N/A × N/A，320436 bytes。
- `deep1M/deep1M_learn.fvecs`：300000 × 256，308400000 bytes。
- `deep1M/deep1M_groundtruth.ivecs.lshbox`：N/A × N/A，191631 bytes。
- `deep1M/deep1M_groundtruth.ivecs`：1000 × 100，404000 bytes。

## 交付与限制

`DEEP256_SPECTRA.png`为四联谱图；`SUMMARY.csv`是可复算汇总；`RESULTS.json`包含全谱、样本/分区哈希；`AUDIT.json`检查历史保护与本轮GPU释放。原始文件和诊断分区仅存本地独立.cache。未测检索性能，不能由此给出Mode A/B优劣或新的部署建议。
