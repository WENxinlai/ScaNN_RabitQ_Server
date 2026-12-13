# P3-B cuBLAS Tensor Core 球面分区消融

完成 24/24 配置，72/72 次正式构建。统一 B=8192，选择只依赖 LAION b2 构建耗时，不使用 query/GT。
固定K2000/seed100/20轮，frac1/.5；每配置2完整预热+3fresh构建。GPU FP32底库→中心、全量标签和CSR，含采样/初始化/转换/工作区；排除上传/JIT/质量核查。每配置另做1次分项构建。
b0复用P3-A v1逻辑；b1换为8路分段CUDA更新；b2预分配分数缓冲、float4 warp argmax直接写回；b3双缓冲双流。所有档位TF32和FP16降精度归约关闭。保留旧builder预计算和每轮GPU bookkeeping，避免无关优化混入。
P3-A归档使用B4096；若本轮选择8192，历史v1与b0差异同时包含批大小变化，不称纯跨时间复现。旧结果与生产代码保持不变。

|数据集|frac|实现|中位秒|SD秒|相对同轮b0|相对归档FP32|Recall有符号差pp|目标门禁|Recall±.05pp参考|
|---|---:|---|---:|---:|---:|---:|---:|---|---|
|LAION|1.0|b0_cublas_fp16_async|1.1147|0.0036|1.000×|3.597×|+0.041 至 +0.055|True|False|
|LAION|1.0|b1_cublas_cuda_update|1.0121|0.0010|1.101×|3.962×|+0.041 至 +0.052|True|False|
|LAION|1.0|b2_vec_argmax_buf|0.9907|0.0012|1.125×|4.047×|+0.041 至 +0.052|True|False|
|LAION|1.0|b3_dual_stream_overlap|0.9904|0.0147|1.125×|4.049×|+0.041 至 +0.052|True|False|
|LAION|0.5|b0_cublas_fp16_async|0.6115|0.0008|1.000×|3.500×|-0.022 至 +0.006|True|True|
|LAION|0.5|b1_cublas_cuda_update|0.5648|0.0040|1.083×|3.789×|-0.014 至 +0.007|True|True|
|LAION|0.5|b2_vec_argmax_buf|0.5536|0.0035|1.105×|3.866×|-0.014 至 +0.007|True|True|
|LAION|0.5|b3_dual_stream_overlap|0.5534|0.0024|1.105×|3.867×|-0.014 至 +0.007|True|True|
|COHERE|1.0|b0_cublas_fp16_async|1.5357|0.0063|1.000×|3.732×|-0.033 至 -0.027|True|True|
|COHERE|1.0|b1_cublas_cuda_update|1.3602|0.0048|1.129×|4.213×|-0.033 至 -0.014|True|True|
|COHERE|1.0|b2_vec_argmax_buf|1.3430|0.0115|1.144×|4.268×|-0.033 至 -0.014|True|True|
|COHERE|1.0|b3_dual_stream_overlap|1.3158|0.0075|1.167×|4.356×|-0.033 至 -0.014|True|True|
|COHERE|0.5|b0_cublas_fp16_async|0.8300|0.0015|1.000×|3.643×|-0.014 至 -0.006|True|True|
|COHERE|0.5|b1_cublas_cuda_update|0.7487|0.0066|1.109×|4.038×|-0.009 至 +0.001|True|True|
|COHERE|0.5|b2_vec_argmax_buf|0.7364|0.0022|1.127×|4.106×|-0.009 至 +0.001|True|True|
|COHERE|0.5|b3_dual_stream_overlap|0.7304|0.0053|1.136×|4.139×|-0.009 至 +0.001|True|True|
|GIST|1.0|b0_cublas_fp16_async|1.8479|0.0055|1.000×|3.820×|-0.070 至 +0.020|True|False|
|GIST|1.0|b1_cublas_cuda_update|1.6192|0.0046|1.141×|4.359×|-0.150 至 -0.070|True|False|
|GIST|1.0|b2_vec_argmax_buf|1.5990|0.0029|1.156×|4.415×|-0.150 至 -0.070|True|False|
|GIST|1.0|b3_dual_stream_overlap|1.5663|0.0110|1.180×|4.507×|-0.150 至 -0.070|True|False|
|GIST|0.5|b0_cublas_fp16_async|0.9990|0.0096|1.000×|3.733×|-0.380 至 +0.090|True|False|
|GIST|0.5|b1_cublas_cuda_update|0.8940|0.0053|1.118×|4.172×|-0.100 至 +0.020|True|False|
|GIST|0.5|b2_vec_argmax_buf|0.8840|0.0036|1.130×|4.219×|-0.100 至 +0.020|True|False|
|GIST|0.5|b3_dual_stream_overlap|0.8610|0.0088|1.160×|4.332×|-0.100 至 +0.020|True|False|

## 分项计时与实际重叠

GEMM事件和argmax事件各自在所属流测量，assignment_span_s在父流计入两流join后的联合跨度。b3的argmax_or_overlap_s就是该跨度，包含重叠的GEMM，不能再次与assign_gemm_s相加；b0-b2该字段为argmax加输出拷贝。图只堆叠一次联合跨度，分项来自独立插桩构建，不冒充正式中位数。
独立Nsight Systems在GPU1捕获3次LAION完整分配（底库前2000条作固定中心，仅作调度诊断）：GEMM kernel总和 96.114 ms，argmax总和 36.128 ms，两类kernel实际重叠 12.594 ms；相当于argmax时间的 34.86%。只描述这次诊断，不替代正式构建收益。
- LAION全量逐层加速：CUDA更新 1.101×，缓冲复用+向量argmax 1.022×，双流 1.000×；小于1表示变慢，不删点。
- COHERE全量逐层加速：CUDA更新 1.129×，缓冲复用+向量argmax 1.013×，双流 1.021×；小于1表示变慢，不删点。
- GIST全量逐层加速：CUDA更新 1.141×，缓冲复用+向量argmax 1.013×，双流 1.021×；小于1表示变慢，不删点。

## 质量与归约波动

每次正式构建核验有限值、单位范数、CSR、2048条FP64最佳中心偏差及全库FP64平均余弦目标。与P3-A同frac同trial初始中心/数据hash对齐，目标差≤1e-3。共享Full FP16 K-tiled扫描器、FP32 L2路由，完整10K/10K/1K查询与tc32/96/64。Recall差以百分点报告，±.05pp是参考标记，不作为本轮删除或改参依据。原始记录quality_pass仅指FP64目标门槛，不表示Recall参考线全部满足。FP32 async只在frac1存在，frac.5字段留空并显式标available=False。
单流/双流测试核对缓冲边界、并列、NaN/Inf、尾块、非默认流、重复覆盖与完整20轮轨迹；另有compute-sanitizer memcheck/synccheck。静态依赖为slot consumed→GEMM→ready→argmax→consumed，父流在更新/释放前join两流。

## 显存与外部比较

NVML以10ms目标间隔独立采样进程构建窗口峰值，报告三次均值与SD；是采样峰值，不是连续时间精确峰值。Torch活跃峰值独立记录，均包含GPU输入。
|数据集|frac|b3 NVML MiB±SD|Torch活跃 MiB|相对归档E-means|
|---|---:|---:|---:|---:|
|LAION|1.0|3650.67±31.64|3170.45|1.552×|
|LAION|0.5|5064.00±29.46|4598.43|2.777×|
|COHERE|1.0|5165.33±21.01|4686.53|1.678×|
|COHERE|0.5|7322.67±31.64|6842.38|3.023×|
|GIST|1.0|6290.67±31.64|5805.06|1.739×|
|GIST|0.5|8989.33±21.01|8496.15|3.163×|

Faiss GPU spherical为20轮且保留内部CPU更新/传输；E-means为5epochs；cuVS hierarchical归档为100轮，不混称默认20轮。原生默认20轮只有fit/predict耗时，没有独立CSR，不能据此虚构同边界总构建加速比。BASELINE_COMPARISON保留源路径/hash/训练配置/计时范围；外部比值为历史、不同训练量对照，不证明同质量同日加速。

## 交付

P3B_ABLATION_BREAKDOWN.png；P3B_BUILD_TIME_COMPARISON.png。全部原始正式点、预选点、分项、审计和失败证据均保留。

## b3与FP32异步历史波动对照

|数据集|frac|b3目标最大绝对差|b3 Recall差pp|P3-A FP32 async差pp|b3−FP32 async差pp|
|---|---:|---:|---:|---:|---:|
|LAION|1.0|1.8980879e-05|+0.041 至 +0.052|-0.016 至 +0.020|+0.032 至 +0.057|
|LAION|0.5|1.2161689e-05|-0.014 至 +0.007|N/A（未归档）|N/A（未归档）|
|COHERE|1.0|2.2128251e-06|-0.033 至 -0.014|-0.026 至 +0.013|-0.027 至 -0.007|
|COHERE|0.5|2.3233942e-06|-0.009 至 +0.001|N/A（未归档）|N/A（未归档）|
|GIST|1.0|2.3593726e-06|-0.150 至 -0.070|+0.070 至 +0.090|-0.240 至 -0.140|
|GIST|0.5|1.9732759e-06|-0.100 至 +0.020|N/A（未归档）|N/A（未归档）|

该对照展示观察到的变化范围，不能将三次历史重复视作统计置信区间，也不能仅据差异范围证明FP16或CUDA归约是唯一原因。

测量完成。b3是否优于b2以逐集实测为准，不因使用双流就宣称性能更高。目标函数门禁：True；Recall参考线完整记录，不将数值审计通过等同于所有质量点完全相同。

## 设备迁移记录

用户确认后，LAION frac1四档在GPU1完成，其余20配置在GPU6执行；每个(dataset,frac)四档始终同卡串行独占。每条CSV记录gpu_uuid。批大小预选和Nsight重叠诊断来自GPU1，不当成GPU6的实测重叠比例。GPU1被其他用户占用时仅暂停并停止本任务的等待队列，未干扰对方。
