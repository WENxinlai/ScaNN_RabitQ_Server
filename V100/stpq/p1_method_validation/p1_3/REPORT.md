# Base-only allocation and generalization

总体决策见 [总报告](../REPORT.md)。本报告保留该实验的协议与完整核心数据。

## 协议、输入与实现

起始提交 `8916d78cd7dc2f6476dd5e97c59b26d41f36fc18`；全部新增文件位于两个 P1 独立目录。使用 TCR Python / PyTorch 2.6.0+cu124 / V100 sm_70，关闭 TF32 和 FP16 降精度归约。正式 GPU 查询不读取原始 FP32 底库。原始底库只用于编码、精确GT和误差参考。

三个主集沿用原生 cuVS K=2000 分区、未中心化残差二阶矩 PCA、原始ID/零向量映射和固定随机/Top100近邻对。OpenAI、DEEP沿用各自历史分区并补齐同分区 native 误差/存储参考；它们不是三主集的原生 cuVS 分区来源。DEEP native buffer 实际为128D补齐，原始向量为96D，显存按实际 buffer计入。LAION-Text保留历史谱定义，未混入主分配器的二阶矩谱。

计时：同数据集同一张独占V100，正反序交替5轮，每时段2次预热+3次同步 wall-clock；10组均值取中位数/IQR，query级质量与round-direction级速度比各做2000次seed100配对bootstrap。边界为GPU FP32 query到GPU原始Top10 IDs，包含旋转/路由/调度/两阶段/零向量处理，排除建库、JIT、传输。阶段CUDA事件另采，不与wall-clock强行相加。

oracle为锁定的Top3候选、A0/A1/A2选中配置及历史部署/S4/S5配置的并集，不是所有可能CUDA实现的全局最优。正式oracle轮次对已部署形状使用生产特化内核，其他形状使用新通用内核；CPU暂存索引只发生在预热前，计时内完整GPU resident。初轮通用内核oracle保留在 `generic_oracle_reference/`，选型没有回调。

## P1-3：自动分配器与独立泛化

A0在相同显存、8-bit及执行形状空间内最小化理论失真；A1额外E1≥.70；A2额外E1≥.76/.77。A3按五个E1阈值及相邻宽度筛选，每模板/宽度保留Top3，另有Top1消融。选择仅用base伪查询，排除自身后精确Top100；默认512，嵌套128/2048，seed42/100/2026。每个候选编码后复用到全部规模/seed，GT和native参考也复用。

| Dataset | Allocator | Selected | Recall | RMSE | QPS | Quality | QPS / oracle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LAION | A3_Top3 | 224b9_288b7 | 0.95420 | 9.295e-05 | 396,050 | FAIL | — |
| LAION | A3_Top1 | 224b9_288b7 | 0.95420 | 9.295e-05 | 396,050 | FAIL | — |
| LAION | A0 | 256b9_256b7 | 0.95811 | 8.562e-05 | 378,835 | FAIL | — |
| LAION | A1 | 256b9_256b7 | 0.95811 | 8.562e-05 | 378,835 | FAIL | — |
| LAION | A2_076 | 256b9_256b7 | 0.95811 | 8.562e-05 | 378,835 | FAIL | — |
| LAION | A2_077 | 256b9_256b7 | 0.95811 | 8.562e-05 | 378,835 | FAIL | — |
| COHERE | A3_Top3 | 192b16_192b8_384b4 | 0.96651 | 2.967e-05 | 337,784 | PASS | 1.000 |
| COHERE | A3_Top1 | 192b16_192b8_384b4 | 0.96651 | 2.967e-05 | 337,784 | PASS | 1.000 |
| COHERE | A0 | 224b10_32b8_512b7 | 0.96817 | 2.507e-05 | 190,190 | PASS | 0.563 |
| COHERE | A1 | 224b10_32b8_512b7 | 0.96817 | 2.507e-05 | 190,190 | PASS | 0.563 |
| COHERE | A2_076 | 224b10_32b8_512b7 | 0.96817 | 2.507e-05 | 190,190 | PASS | 0.563 |
| COHERE | A2_077 | 224b10_32b8_512b7 | 0.96817 | 2.507e-05 | 190,190 | PASS | 0.563 |
| GIST | A3_Top3 | 192b16_384b8_384b4 | 0.91230 | 1.678e-05 | 301,955 | PASS | 0.913 |
| GIST | A3_Top1 | 192b16_384b8_384b4 | 0.91230 | 1.678e-05 | 301,955 | PASS | 0.913 |
| GIST | A0 | 224b10_32b8_704b7 | 0.91360 | 1.697e-05 | 173,877 | PASS | 0.525 |
| GIST | A1 | 224b10_32b8_704b7 | 0.91360 | 1.697e-05 | 173,877 | PASS | 0.525 |
| GIST | A2_076 | 224b10_32b8_704b7 | 0.91360 | 1.697e-05 | 173,877 | PASS | 0.525 |
| GIST | A2_077 | 224b10_32b8_704b7 | 0.91360 | 1.697e-05 | 173,877 | PASS | 0.525 |
| OPENAI | A3_Top3 | 256b16_768b8_512b4 | 0.97540 | 1.618e-05 | 317,958 | PASS | 1.000 |
| OPENAI | A3_Top1 | 256b16_768b8_512b4 | 0.97540 | 1.618e-05 | 317,958 | PASS | 1.000 |
| OPENAI | A0 | 32b16_1440b8_64b4 | 0.47284 | 2.397e-05 | 461,442 | FAIL | — |
| OPENAI | A1 | 224b10_32b8_1280b7 | 0.97501 | 2.214e-05 | 219,592 | PASS | 0.691 |
| OPENAI | A2_076 | INFEASIBLE | — | — | — | FAIL | — |
| OPENAI | A2_077 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A3_Top3 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A3_Top1 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A0 | 32b9_64b7 | 0.81884 | 3.091e-04 | 133,740 | FAIL | — |
| DEEP | A1 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A2_076 | INFEASIBLE | — | — | — | FAIL | — |
| DEEP | A2_077 | INFEASIBLE | — | — | — | FAIL | — |

失败质量点的QPS regret不定义为有效部署性能目标，表中留空；其真实QPS仍保留。候选生成召回定义为“oracle中正式质量达标点被Top3池覆盖的比例”，并另列是否包含最快达标oracle。此oracle范围有限，不能外推为全局最优。

| Dataset | Top3 count | Oracle count | Candidate-generation recall | Fastest oracle in pool |
| --- | --- | --- | --- | --- |
| LAION | 16 | 16 | 1.000 | True |
| COHERE | 32 | 32 | 1.000 | True |
| GIST | 39 | 40 | 0.929 | True |
| OPENAI | 28 | 29 | 1.000 | True |
| DEEP | 0 | 1 | — | False |

| LODO held-out | Pseudo count from other base datasets | Selected | Test Recall | Quality |
| --- | --- | --- | --- | --- |
| LAION | 512 | 224b9_288b7 | 0.95420 | FAIL |
| COHERE | 128 | 192b16_192b8_384b4 | 0.96651 | PASS |
| GIST | 128 | 160b16_416b8_384b4 | 0.91180 | FAIL |
| OPENAI | 2048 | INFEASIBLE | — | FAIL |
| DEEP | 128 | INFEASIBLE | — | FAIL |

LODO的样本规模选择规则在初始协议预注册；独立CPU进程只读取五个base校准SELECTION_LOCK，文件访问清单见 `LODO_LOCK.json`。允许留出集自身base正常建库校准，禁止正式query/GT参与参数选择。不能把这组有限数据集上的探索性验证当作已经证明的跨域泛化定理。

| Dataset | 512-query seed selections (100/42/2026) | Unique choices | Formal Recall range |
| --- | --- | --- | --- |
| LAION | ['224b9_288b7', '64b10_192b8_256b7', '128b10_128b8_256b7'] | 3 | 0.95420–0.95834 |
| COHERE | ['192b16_192b8_384b4', '192b16_192b8_384b4', '192b16_192b8_384b4'] | 1 | 0.96651–0.96651 |
| GIST | ['192b16_384b8_384b4', '192b16_384b8_384b4', '160b16_416b8_384b4'] | 2 | 0.91180–0.91230 |
| OPENAI | ['256b16_768b8_512b4', '256b16_768b8_512b4', None] | 2 | 0.97540–0.97540 |
| DEEP | [None, None, None] | 1 | —–— |

LAION的伪查询可行配置在正式测试上仍可能失败，说明必要Coverage约束和小样本base质量通过并非正式质量的充分条件。多候选择优还会增加选择噪声；本轮保留Top3与Top1的全部差异，没有利用测试集重新筛池。

### 校准成本

| Dataset | Generator | Candidates | Pseudo GT s | Encoding s | Quality s | GPU timing s | Torch peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LAION | Top3 | 16 | 0.98 | 98.96 | 8.26 | 16.89 | 5504.1 |
| LAION | Top1 | 8 | 0.98 | 47.32 | 3.99 | 8.42 | 5504.1 |
| COHERE | Top3 | 32 | 1.03 | 247.49 | 15.12 | 38.79 | 8282.4 |
| COHERE | Top1 | 14 | 1.03 | 108.39 | 6.51 | 17.49 | 8282.4 |
| GIST | Top3 | 39 | 1.40 | 365.20 | 19.07 | 32.23 | 10326.7 |
| GIST | Top1 | 18 | 1.40 | 171.66 | 8.80 | 15.05 | 10326.7 |
| OPENAI | Top3 | 28 | 1.42 | 398.07 | 14.03 | 33.76 | 16465.3 |
| OPENAI | Top1 | 12 | 1.42 | 171.84 | 6.03 | 14.90 | 16465.3 |
| DEEP | Top3 | 0 | 0.67 | 0.00 | 0.00 | 0.00 | 0.0 |
| DEEP | Top1 | 0 | 0.67 | 0.00 | 0.00 | 0.00 | 0.0 |

这里量化编码复用冻结PCA，不是重新拟合PCA的fresh建库基准。Top1成本是同一运行已复用子集的阶段工作量求和，不是单独重跑wall-clock。`native_build_s`原始字段包含Context加载/哈希/PCA准备及native构建，应解释为context/native setup；总worker时间还含native误差参考、布局、记录等。峰值包括FP32底库及构建工作区，不等于常驻索引；NVML100ms采样与Torch active峰值均存档。不能把此峰值当作索引大小。DEEP的A3候选池为空，其共享GT/FP16/native参考仍为A0/oracle对照生成，不应当作A3部署时不可避免的开销。

| Dataset | Generator | Single cached-PCA build s | Attributed validation s | Extra fraction | NVML peak MiB |
| --- | --- | --- | --- | --- | --- |
| LAION | Top3 | 5.44 | 135.88 | 0.960 | 6858.0 |
| LAION | Top1 | 5.44 | 71.50 | 0.924 | 6858.0 |
| COHERE | Top3 | 6.01 | 318.01 | 0.981 | 10030.0 |
| COHERE | Top1 | 6.01 | 149.00 | 0.960 | 10030.0 |
| GIST | Top3 | 7.65 | 437.53 | 0.983 | 12522.0 |
| GIST | Top1 | 7.65 | 216.54 | 0.965 | 12522.0 |
| OPENAI | Top3 | 12.22 | 472.87 | 0.974 | 19792.0 |
| OPENAI | Top1 | 12.22 | 219.77 | 0.944 | 19792.0 |
| DEEP | Top3 | — | 4.64 | — | 1714.0 |
| DEEP | Top1 | — | 4.64 | — | 1714.0 |

上述额外比例以本轮固定PCA下单个入选表示的构建为参照，校准工作包括全部锁定规模/seed敏感性验证；不是生产环境默认512条校准的最小成本，也不是fresh PCA全准备时间的占比。

| File | Meaning |
| --- | --- |
| ALLOCATOR_COMPARISON.csv | Measured or derived artifact; see locked protocol |
| CALIBRATION_COST.csv | Measured or derived artifact; see locked protocol |
| LEAVE_ONE_DATASET_OUT.csv | Measured or derived artifact; see locked protocol |
| SEED_STABILITY.csv | Measured or derived artifact; see locked protocol |
