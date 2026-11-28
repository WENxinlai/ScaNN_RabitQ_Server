# [6] SemHash：Fast Multimodal Semantic Deduplication & Filtering

**类型与来源：** MinishLab 软件项目，非研究论文。依据本地 [README 快照](../resources/06_SemHash_README.md)；[官方仓库](https://github.com/MinishLab/semhash)。README 的推荐引用列作者 Thomas van Dongen、Stephan Tulkens，年份 2025，DOI `10.5281/zenodo.17265942`；本地快照没有记录下载时的 commit，文件指纹见 [SOURCES.json](../SOURCES.json)。

**一句话概括：** 用可替换的 embedding 与近邻检索后端，把语义去重、离群点过滤和代表样本选择封装为易用接口。

- **Motivation｜动机：** 让用户直接对文本列表、多列记录或多模态数据执行去重，既支持集合内部清理，也支持跨集合比较，例如测试集对训练集去重。（README 开篇、Main Features）
- **Idea / contribution｜实现思路：** 文本默认使用 Model2Vec 生成表示，近邻搜索由 Vicinity 提供；本地 README 的默认 ANN 后端为 USearch，也可选择 BASIC 精确后端或 FAISS。用户可传入预计算 embedding，图像等模态可提供自定义编码器。结果对象记录保留项、被过滤项及对应重复对象，并支持查看边界样本、调整阈值。（Quickstart；Using custom ANN backends；Initializing from embeddings；Inspecting Deduplication Results）
- **Experiment｜材料提供的证据：** README 报告 CPU 上约 67 秒处理 180 万条文本，但这一段未列硬件、阈值、重复率和完整计时边界，而是链接到单独的 benchmarks 目录。因此该数字只能记作项目方在 README 中的性能陈述，不能直接作为与本地 GPU 测量同口径的比较。（Benchmarks）

**总结：** SemHash 的这份资料展示了“embedding＋近邻检索＋可检查去重结果”的软件接口与应用范围；README 中的功能说明和性能陈述，应与正式论文实验数据分开引用。
