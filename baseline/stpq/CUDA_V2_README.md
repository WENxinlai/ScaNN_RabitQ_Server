# Decoupled-STPQ CUDA v2

独立实验实现，生产代码不变。协议与网格见 `CUDA_V2_PROTOCOL.md`；结果见
`V100/stpq/cuda_v2/REPORT.md`，v1 结果保留在 `V100/stpq/cuda_v1/`。

## 实现入口

|文件|作用|
|---|---|
|`cuda_v2.py`|编译、查询流程、融合/独立精排切换、全维FP16对照、自适应分流|
|`decoupled_stage1_v2.cu`|沿用v1 head WMMA，加LOCAL_K=12；支持12/16/32/64/128|
|`fused_merge_rerank.cu`|每block一query，shared heap多路归并＋4warp int8尾码精排，输出Top10|
|`full_fp16_tiled.cu`|全维FP16对照，query/candidate双侧64维分块，6KiB共享内存|
|`prepare_cuda_v2.py`|LAION 990448 base＋10000 query、base-only KMeans与精确cosine GT|
|`bench_cuda_v2.py`|完整数值门槛、正式正反序计时、独立阶段诊断、常驻字节|
|`test_cuda_v2.py`|45组小规模融合对齐、边界/并列、全维FP16检查|
|`audit_cuda_v2.py`|新LAION分区128条分散真实query的独立完整PyTorch参考|
|`recheck_cuda_v2.py`|波动、融合回退和目标点反序复核|
|`analyze_cuda_v2.py`|聚合CSV、固定配置曲线、阶段图及报告|

## 查询调用

索引由原 `build_decoupled.build` 构建，复用固定分区。head为FP16、tail为signed int8、
每32维一个FP16 scale，原样保留v1的PCA与表示。`q`为GPU上归一化FP32二维张量。

```python
from baseline.stpq.cuda_v2 import search

# GIST本轮配置；R与local_k必须区分。
ids, scores, extra = search(index, q, top_c=64, r=64, local_k=16, fused=True)

# 同样的Stage1和候选，单独归并＋精排，供消融。
ids_ref, scores_ref, _ = search(index, q, 64, 64, 16, fused=False)
```

LOCAL_K是每query每簇保留的head候选数，R是跨簇全局候选数；LOCAL_K<R可能丢失本应
进入全局TopR的候选。图表每条曲线固定两者，不能把localR的质量替换到local16的时间上。

融合实现先读取每簇已排序的local候选，在shared memory中用堆保留各列表头部、逐次取
最大值，并前进对应列表。得到R个候选后，warp读取tail/scales计算尾部得分并叠加head分数。
候选ID和head分数只在debug模式写回；正常路径直接输出最终Top10。

## 自适应分流

```python
from baseline.stpq.cuda_v2 import AdaptiveSearch

engine = AdaptiveSearch(fp16_index, index, head_energy,
                        energy_threshold=calibrated_threshold,
                        r=64, local_k=16)
ids, scores, _ = engine(q, top_c=64)
```

`D<256`始终走FP16；`D>=256`且head能量比例达到阈值时走STPQ。
**默认阈值为None，走FP16。** 阈值应来自独立校准数据；本轮没有用测试结果反推阈值。
本规则只负责执行分流，不保证任意高维数据上的Recall或加速。对象只保留选中的索引引用，
调用方应释放未选表示的引用，避免同时常驻两种索引。调优后960D FP16使用双侧K-tiling。

## 重现

```bash
CUDA_VISIBLE_DEVICES=4 TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2 \
  /home/lwx/.conda/envs/TCR/bin/python baseline/stpq/test_cuda_v2.py
# 正式协议已确认；重跑前确认GPU空闲，不覆盖需保留的结果目录。
CUDA_VISIBLE_DEVICES=4 TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2 \
  /home/lwx/.conda/envs/TCR/bin/python baseline/stpq/bench_cuda_v2.py SIFT
/home/lwx/.conda/envs/TCR/bin/python baseline/stpq/analyze_cuda_v2.py
```

`run_cuda_v2.py`为SIFT→GIST→LAION准备→LAION串行队列，遇失败立即停止。
全量索引、GT和数据缓存留在`.cache/stpq/`，不上传Git；CSV、JSON、PNG与报告上传。
准备成本为独立观察值，缓存加载与fresh准备分列；本轮不声称测了三次fresh build。
