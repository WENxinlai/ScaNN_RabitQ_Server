# T2I 完整显存比较：首轮协议

2026-10-23 用户确认：先完成 T2I 两方法显存对比。代码入口 `python -m baseline.similarity_join_analysis.memory.run`。

## 目的与固定条件

比较 Ours / CAGRA 在 Recall@10 ≥ .95 下的完整索引常驻显存、查询临时空间、fresh-build 峰值。T2I 1M×200，独立 query 前1000/10000，复用经过指纹验证的归一化 cosine GT。单张空闲V100，各方法/重复使用独立进程，严格串行。

Ours：P0 索引，K2000/T.1/seed100/100轮/tol1e-5，8-bit、128量化候选，cuda_cached/fused；v6 q32 alias、histogram、无context，top_c48。七张量指纹必须匹配P0。

CAGRA：历史同版本 cuVS 环境，FP32 输入的 sqeuclidean（归一化后与 cosine 排序等价），graph_degree32/intermediate64/nn_descent20。复用 `V100/anns_confirmed/T2I/cagra_repeat.json` 中达标最快点：

| batch | itopk_size | max_iterations | search_width | 历史Recall |
|---|---:|---:|---:|---:|
| 1000 | 128 | 48 | 4 | .95060 |
| 10000 | 512 | 192 | 1 | .95803 |

两方法搜索参数固定，不新增扫描。CAGRA 重复搜索可能非确定，保存每次结果哈希与Recall，核验每个返回距离；每个检查点均须达标才可标为等质量比较。若未达标，记录失败，不自行扩大搜索预算。

## 生命周期与计数

- 三次独立 fresh build 显存测量，每次从GPU输入开始，计入预计算/工作区/聚类/量化/重排/必要同步。未加载索引缓存。
- Ours 统计唯一 tensor storage，包含补齐维度、codes/scales/norms/IDs/assignments/centers/P。当前程序保留的 `self.x` 单列；验证释放后结果逐位一致，再报告search-ready占用。
- CAGRA GPU构建可借用输入向量。检查 index dataset 指针是否位于输入存储范围；若是，将输入 owner 保留为索引一部分，绝不能释放后把显存减少称为收益。暴露的dataset stride在当前Python接口中可能是元素步长，不据此计算物理分配或复制该view。
- 常驻状态不含 query / GT /输出缓存。每个batch只上传该batch query；CPU保存验证结果。GPU GT从不常驻。
- 查询预热2次，分别做3次内存诊断：计入全部动态分配/准备/搜索/top-k，输出仍存活时读峰值。输入query字节单列。Ours/PyTorch allocated和reserved；CAGRA/RMM池上方统计live allocation、池下方统计reservation，两者均报告覆盖范围。
- 独立的 `--mode timing` 进程不安装RMM计数器，另做一次索引准备供查询计时，预热2次＋3×3连续墙钟；与内存实验分开。该次准备不混入三次内存构建峰值。排除IO/归一化/H2D/D2H/GT/JIT；包含完整query预处理/任务准备/扫描/最终top-k。静态准备包含在构建，T2I无额外context。
- allocator peak不等于进程物理峰值；保留nvidia-smi监控，采样最大值明确是下界，不能与分配计数混称精确峰值。CUDA context/库内部及绕过资源的分配可能不在计数范围内。
- 完整过程审计GPU其他进程；受干扰运行保留但不用于结论。原图和旧测量均不覆盖。

## cuVS IVF-RaBitQ 后续接入审计

本地可执行文件 `cuvs_rabitq/cpp/build/bench/ann/CUVS_IVF_RABITQ_ANN_BENCH`，C++ API为 `cpp/include/cuvs/neighbors/ivf_rabitq.hpp`，包装器 `cpp/bench/ann/src/cuvs/cuvs_ivf_rabitq_wrapper.h`。本地Python没有对应IVF-RaBitQ封装，不能复用CAGRA Python入口。

历史SIFT为原始L2；历史T2I部分配置未达.95，另有不同K/bit/GT的配置，均不能直接作当前等质量显存证据。先统一归一化输入/GT和明确8-bit编码，单独确认nprobe网格再测试。

源码 `cpp/src/neighbors/ivf_rabitq/gpu_index/ivf_gpu.cu` 和 `initializer_gpu.cu` 使用大量 cudaMallocAsync/cudaFreeAsync，单独RMM adaptor会漏计。后续需要同步采集CUDA默认异步内存池used/reserved高水位、RMM和进程采样，审计两者覆盖/重叠后再汇总；不能把RMM小数值当完整显存。现阶段完成的是接入可行性/计数覆盖审计，尚未实现该baseline的完整显存worker。

## 验证与产物

小规模4096×200、query17/64验证生命周期及返回分数，不用于性能结论。保留开发期失败JSON（错误释放借用输入、重复结果检查过严），以最后成功检查为准。计数器还需通过已知分配大小与storage alias校验。

结果目录 `V100/similarity_join_analysis/20261023_memory_v1/`。报告按目的、设置、结果、解释、限制、下一步组织；仅PNG。生产kernel和baseline参数不改。
