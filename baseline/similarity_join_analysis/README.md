# Similarity join 优势验证

总计划：[`../SIMILARITY_JOIN_ADVANTAGE_PLAN.md`](../SIMILARITY_JOIN_ADVANTAGE_PLAN.md)。
本目录为独立分析工具，不改变生产查询/默认配置。

## 已确认第一阶段

- T2I1M：batch1000/10000，top_c48，v6q32，无context。
- SIFT1M：batch1000/top_c40/v9q32；batch10000/top_c32/v8q64，均有context。
- 比较同扫描backend的reference/histogram路由，诊断回放与生产结果逐元素一致。
- 固定同一10K query：T2I v6q32/c48、SIFT v9q32/c40，均histogram；10×1000与1×10000正反序计时，核对候选/ID/分数相同。
- 预热2次＋3×3；排除IO/归一化/传输/GT/JIT/build，context准备单列。详见计划4.1节。

## 复现

新建唯一结果目录；不要重跑覆盖已归档目录。运行前检查GPU空闲，变化网格先确认。

```bash
cd /home/lwx
export CUDA_VISIBLE_DEVICES=5 CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH=/home/lwx TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
out=V100/similarity_join_analysis/<新的唯一目录>
python -m baseline.similarity_join_analysis.test_stages --output "$out/CORRECTNESS.json"
bash baseline/similarity_join_analysis/run_stages.sh 5 "$out"
python -m baseline.similarity_join_analysis.summarize --results "$out"
```

`test_stages.py`执行24项合成合同检查，覆盖D128/D256、三个当前backend、两路由、context开关、空簇/短簇、分批结果一致。
`profile.py`创建并校验P0索引指纹后，运行正式非插桩计时、独立事件及CUPTI。不使用旧GT度量，不将一次索引准备解释为正式fresh-build性能测量。
`stages.py`是诊断回放：元数据阶段提前执行独立ID cast，回放墙钟另列；scan wrapper含初始化/tile准备，不能当纯扫描kernel。
`summarize.py`校验结果、工作量哈希和GPU采样，生成CSV、报告和两张PNG。

原始工作量包括每query候选簇/扫描量及每簇查询数，保存在压缩JSON；这是统计数据，不含原始embedding或完整索引。逻辑读取字节不能标成硬件DRAM流量。

## 已归档

`V100/similarity_join_analysis/20261023_stage_v1/`：8个部署阶段点＋4个固定query调度点，24项合同验证通过。固定query整批相对分批T2I2.262×、SIFT1.895×；小batch若干组计时仍有波动，报告全部原始/反序组，不替换历史性能曲线。

首轮本身不能归因于某个单一设计，也不产生新的跨方法优势结论。

第二阶段T2I融合top10消融已完成：代码和协议在`fusion/`；结果`V100/similarity_join_analysis/20261023_fusion_v1/`。固定P0/c48/v6q32/histogram，两batch当前融合相对写候选分数后独立选择为1.135×/1.349×，局部及最终ID/分数一致。24项合成检查、memcheck通过。完整连续查询计时与历史split-sum分开；实际中间分数空间与预分配容量分开报告。

单query/共享、普通CUDA内积消融及三方法完整显存对照尚未完成。生产扫描与默认配置保持不变。

第三阶段`sharing/`已实现16/32-query共享三对照，24组合成正确性及memcheck通过；正式网格已获确认，八卡占用时由`queue.py`等待稳定空闲窗口。状态见`20261023_sharing_v1/QUEUE_STATUS.json`，成功产物见`RESULT_POINTER.json`。本轮只验证16→32共享，单query对照仍待设计。

第三阶段现已完成：最终`formal_attempt_002`在GPU2通过全部审计，GPU7的`formal_attempt_001`受竞争而排除。同容量共享倍率1.086×/1.105×，当前较小容量整体方案1.229×/1.320×；小batch当前版9组有11.1%最大/最小波动，完整保留并标注。详细报告按实验目的、对照、结果、解释与限制分项说明。
