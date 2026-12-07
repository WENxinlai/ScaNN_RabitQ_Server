# 分区构建显存诊断

与原2A耗时独立。NVML进程峰值含CUDA上下文和池，是离散采样观察值；Faiss活跃峰值仍未知，不拿Torch计数代替。无额外查询扫描。

请求采样周期10ms，实际间隔会受调度/API影响；SUMMARY.csv记录最大间隔和样本数。每项取3次构建窗口内观察到的最大峰值，未把未完成方法计入。

|数据集|方法|进程采样峰值GiB|活跃峰值GiB|最大采样间隔ms|
|---|---|---:|---:|---:|
|SIFT|Spherical K-Means (Ours, frac=1)|1.418|0.563|157.6|
|SIFT|Spherical K-Means (Ours, frac=0.5)|1.670|0.796|209.2|
|SIFT|Faiss GPU Spherical (frac=1)|2.365|N/A|192.4|
|SIFT|Faiss GPU Spherical (frac=0.5)|2.605|N/A|143.5|
|SIFT|cuVS Balanced / Hierarchical|0.809|0.515|158.6|
|LAION|Spherical K-Means (Ours, frac=1)|4.271|1.979|210.4|
|LAION|Spherical K-Means (Ours, frac=0.5)|5.197|2.918|239.7|
|LAION|Faiss GPU Spherical (frac=1)|3.836|N/A|192.9|
|LAION|Faiss GPU Spherical (frac=0.5)|4.727|N/A|190.9|
|LAION|cuVS Balanced / Hierarchical|2.270|1.966|196.5|
|GIST|Spherical K-Means (Ours, frac=1)|7.664|3.672|221.6|
|GIST|Spherical K-Means (Ours, frac=0.5)|9.414|5.457|191.5|
|GIST|Faiss GPU Spherical (frac=1)|5.527|N/A|228.6|
|GIST|Faiss GPU Spherical (frac=0.5)|7.262|N/A|219.3|
|GIST|cuVS Balanced / Hierarchical|4.053|3.748|212.8|

## 读图结论

这些值衡量构建时的GPU容量需求，包含输入、临时工作区、上下文和内存池。最终查询索引常驻存储见 ../presentation/INDEX_MEMORY.png。
补测过程的耗时只作诊断，分区速度对照仍使用原stage2A三次正式结果（../presentation/local/PARTITION_TIME.png）。

- SIFT：全量自有球面 1.418 GiB；Faiss全量 2.365 GiB；cuVS balanced 0.809 GiB。自有/Faiss=0.600，自有/cuVS=1.754。
- LAION：全量自有球面 4.271 GiB；Faiss全量 3.836 GiB；cuVS balanced 2.270 GiB。自有/Faiss=1.114，自有/cuVS=1.882。
- GIST：全量自有球面 7.664 GiB；Faiss全量 5.527 GiB；cuVS balanced 4.053 GiB。自有/Faiss=1.387，自有/cuVS=1.891。

frac=0.5同时保留原输入和抽出的训练子集，减少训练样本并不保证降低构建峰值。
因此，耗时优势与显存优势应分别陈述；不能将活跃分配、进程采样峰值与索引存储放在同一组柱子中。
