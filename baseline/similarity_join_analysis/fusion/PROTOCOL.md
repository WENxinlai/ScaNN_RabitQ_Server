# T2I 融合 top-10 对照（2026-10-23）

用户本轮已明确确认：先做 T2I1M、batch1000/10000、固定P0索引、独立query、cosine精确GT、k10、top_c48，单张空闲V100。保持v6 q32 alias、无context、histogram任务准备。

- 当前融合扫描 vs 相同WMMA评分后写候选分数、独立CUDA选局部top10。最后全局top10相同。
- 非融合每个query–cluster任务一个warp，32路各保留top10后做10轮warp归并，避免单线程顺序选择；同分按候选原顺序。
- 分数采用紧凑的簇/任务前缀布局，只写实际扫描的候选，float32。连续候选合并写入。
- 静态容量按最大48个簇的长度和计算，不使用query；准备耗时单列。每次查询的分数分配、GPU前缀、选择全计时。实际payload与上界capacity分别报告；上界避免为了精确分配增加D2H同步。
- 预热2次＋3×3，正反序；组波动超过8%再反序检查一次，保留所有组。
- 完整连续墙钟包含预处理/选簇/元数据生成/路由/动态空间/评分/选择/全局top10。排除IO/归一化/传输/GT/JIT/build；不混入历史拆分计时QPS。
- CUDA event/CUPTI和增量活跃分配峰值独立采样，不进正式计时；本轮不采硬件DRAM计数器，不称完整索引显存对比。
- 相同候选，局部/最终ID、分数与Recall一致；合成检查含空簇/短簇/长簇/tile尾部/同分。
- 不改生产backend/default，不重测其他数据集/方法，不重扫预算。

代码在本目录。`fusion.cu`从`baseline/query_kernels/layout_v6.cu`派生，首行保存原始SHA。正式融合对照直接调用生产v6 launcher；实验fork的融合分支只用于正确性检查。

```bash
# 使用TCR，并设置CUDA_HOME、PATH、LD_LIBRARY_PATH、PYTHONPATH、CUDA_VISIBLE_DEVICES。
python -m baseline.similarity_join_analysis.fusion.test_fusion --output <新目录>/CORRECTNESS.json
python -m baseline.similarity_join_analysis.fusion.run --output <同目录>/T2I.json
python -m baseline.similarity_join_analysis.fusion.summarize --results <同目录>
```

源文件指纹与测试结果不一致时拒绝正式运行。所有输出使用新目录，不覆盖历史曲线。
