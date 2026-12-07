# 分区图阅读说明

## 旧图中的方法

- `V100/partition_opt/e2e/BUILD_MEMORY.png` 的 Spherical KMeans 是我们实现的受控 GPU 版本，上限100轮；该图没有 Faiss。
- Warm only 是20轮球面热启动、0轮各向异性中心精修，随后仍执行全量各向异性样本分配。它是当时的消融配置，不等于当前默认 spherical_f1。
- 旧图针对ScaNN优化阶段。新图来自已完成的stage2A，明确列出自有球面frac1/.5与Faiss GPU球面frac1/.5。

## 当前耗时与显存指标

- `local/PARTITION_TIME.png`：SIFT/LAION/GIST的分区准备时间，三次均值±样本标准差；包括抽样、训练、最终全量分配、倒排整理、工作区及同步。
- `PARTITION_TIME.png`：相同口径，包含Cohere与OpenAI，共5数据集。
- `PARTITION_PEAK_MEMORY.png`：可取得的活跃分配峰值，含输入；Faiss标N/A。
- `../partition_memory_diagnostic/PROCESS_PEAK_MEMORY.png`：补测的统一NVML进程采样峰值，含上下文及内存池；原始采样、每次构建窗口和最终汇总均保存在该目录。
- `BUILD_TIME.png`：完整查询索引准备时间，含分区、PCA/量化/编码、布局。
- `INDEX_MEMORY.png`：查询就绪后的完整索引常驻量，不含查询/构建临时峰值。

## 自有全量球面与Faiss/cuVS的分区耗时

|数据集|Ours frac1 (s)|Faiss frac1 (s)|cuVS balanced (s)|Faiss/Ours|cuVS/Ours|
|---|---:|---:|---:|---:|---:|
|SIFT|1.238|4.354|2.236|3.52×|1.81×|
|LAION|4.013|13.175|6.149|3.28×|1.53×|
|GIST|6.997|22.184|10.784|3.17×|1.54×|
|COHERE|5.664|18.486|8.376|3.26×|1.48×|
|OPENAI|11.018|33.747|16.351|3.06×|1.48×|

自有球面与Faiss采用20轮，cuVS保留原生hierarchical 100轮。以上是既定工程配置下的准备时间对照；质量应结合PARTITION_QUALITY.csv检查。E-means在当前数据上构建更快，未从图中省略。

全局样式：baseline/stpq/plot_style.py；绘图入口：baseline/stpq/plot_final_results.py。所有图使用明确方法名、固定配色/纹理、柱顶数值。SOURCES.json与source_records保存来源，历史图片保留。

## 汇报建议

分区阶段优先展示 local/PARTITION_TIME.png，补充统一进程采样峰值图。两张图分别回答“准备分区要多久”和“构建过程中需要多大GPU容量”。INDEX_MEMORY.png用于完整查询索引的存储比较，不将其解读成纯分区内存。
