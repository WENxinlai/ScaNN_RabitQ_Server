# P3-A CUDA 球面分区优化与消融

状态：测量完成；完成 27/27 配置；v3 全部质量门禁：未全部通过。

固定 K=2000、seed=100、严格20轮、frac=1/.5。27配置各2完整预热+3正式独立构建，正式中位数与样本标准差。GPU FP32底库→中心、最终全量标签和CSR，含采样/初始化/转换，排除输入上传/JIT/质量核查。无需修改原生产、partition_opt、cuVS或历史结果。
同一初始中心与训练样本；TF32及FP16降精度归约关闭。v1是FP16 cuBLAS、v2是WMMA融合argmax（不分配[B,K]全局分数）、v3增加排序/CSR与8路分段FP32中心归约及融合归一化。FP32 async额外诊断去同步和定长计数，避免将v1全部收益归于Tensor Core。

|数据集|frac|实现|构建中位秒|SD秒|相对FP32|目标差最大绝对值|Recall差最大绝对pp|质量门禁|
|---|---:|---|---:|---:|---:|---:|---:|---|
|LAION|1.0|PyTorch FP32|4.0098|0.0161|1.000×|0|0.000|PASS|
|LAION|1.0|FP32 asynchronous control|4.0085|0.0059|1.000×|2.177467e-06|0.020|PASS|
|LAION|1.0|FP16 cuBLAS + asynchronous training|1.2995|0.0036|3.086×|1.7946762e-05|0.056|FAIL|
|LAION|1.0|WMMA + fused argmax|9.6551|0.0066|0.415×|1.8457188e-05|0.055|FAIL|
|LAION|1.0|Ours CUDA (fused assignment + CUDA update)|9.5552|0.0072|0.420×|1.8980879e-05|0.052|FAIL|
|LAION|0.5|PyTorch FP32|2.1402|0.0036|1.000×|0|0.000|PASS|
|LAION|0.5|FP16 cuBLAS + asynchronous training|0.7051|0.0015|3.035×|2.8618416e-05|0.023|PASS|
|LAION|0.5|WMMA + fused argmax|5.0783|0.0011|0.421×|2.9044803e-05|0.025|PASS|
|LAION|0.5|Ours CUDA (fused assignment + CUDA update)|5.0350|0.0041|0.425×|1.2161689e-05|0.014|PASS|
|COHERE|1.0|PyTorch FP32|5.7312|0.0045|1.000×|0|0.000|PASS|
|COHERE|1.0|FP32 asynchronous control|5.7213|0.0076|1.002×|7.8158264e-07|0.026|PASS|
|COHERE|1.0|FP16 cuBLAS + asynchronous training|1.6341|0.0048|3.507×|1.3801997e-06|0.022|PASS|
|COHERE|1.0|WMMA + fused argmax|15.5922|0.0054|0.368×|3.0689081e-06|0.036|PASS|
|COHERE|1.0|Ours CUDA (fused assignment + CUDA update)|15.4128|0.0081|0.372×|2.2128251e-06|0.033|PASS|
|COHERE|0.5|PyTorch FP32|3.0233|0.0010|1.000×|0|0.000|PASS|
|COHERE|0.5|FP16 cuBLAS + asynchronous training|0.8819|0.0016|3.428×|6.0620384e-06|0.022|PASS|
|COHERE|0.5|WMMA + fused argmax|8.1860|0.0023|0.369×|7.8953987e-06|0.008|PASS|
|COHERE|0.5|Ours CUDA (fused assignment + CUDA update)|8.1026|0.0023|0.373×|2.3233942e-06|0.009|PASS|
|GIST|1.0|PyTorch FP32|7.0587|0.0127|1.000×|0|0.000|PASS|
|GIST|1.0|FP32 asynchronous control|7.0513|0.0168|1.001×|1.0026531e-06|0.090|FAIL|
|GIST|1.0|FP16 cuBLAS + asynchronous training|1.9828|0.0052|3.560×|3.5462819e-06|0.110|FAIL|
|GIST|1.0|WMMA + fused argmax|19.4609|0.0073|0.363×|1.498399e-06|0.110|FAIL|
|GIST|1.0|Ours CUDA (fused assignment + CUDA update)|19.2353|0.0076|0.367×|2.3593726e-06|0.150|FAIL|
|GIST|0.5|PyTorch FP32|3.7297|0.0071|1.000×|0|0.000|PASS|
|GIST|0.5|FP16 cuBLAS + asynchronous training|1.0646|0.0033|3.503×|1.6172658e-06|0.250|FAIL|
|GIST|0.5|WMMA + fused argmax|10.2264|0.0046|0.365×|1.0921315e-06|0.250|FAIL|
|GIST|0.5|Ours CUDA (fused assignment + CUDA update)|10.1125|0.0014|0.369×|1.9732759e-06|0.100|FAIL|

## 质量口径

每次正式构建全库FP64复算所分配中心的平均余弦，零向量贡献0；2048条FP64全中心核验最大分配偏差。CSR、中心有限值和单位范数均核验。共用Full FP16 K-tiled扫描器与FP32 L2路由，不使用STPQ量化；完整10K/10K/1K查询，top_c=32/96/64，精确Top10 GT，不计查询QPS。每次与同frac、同trial FP32参照比较，目标绝对差≤1e-3、Recall绝对差≤0.05pp。失败点全部保留；速度快不等于质量通过。Recall差有正负，正值为提高；因采用绝对差门禁，提高超过0.05pp也标FAIL，不能将其描述为召回退化。

## 分项与归因

STAGE_BREAKDOWN是正式三次之外单独一次instrumented build。CUDA事件测GPU阶段；融合分配只报fused_assign_s，不能虚拆GEMM/argmax。host_sync_wait_s是CPU转换标量的阻塞，包含GPU等待，不能与GPU时间相加。host_sync_overhead_s是扣除已记账阶段后的剩余估计，含初始化、launch间隙和未计账操作，不是精确同步成本。分项图显示这次instrumented build，正式加速比另由三次无细分插桩构建计算。

- LAION：FP32→FP32 async 1.000×；async→FP16 cuBLAS 3.085×；cuBLAS→融合WMMA 0.135×；WMMA→CUDA更新 1.010×。小于1表示该层变慢，保留实测结果。
- COHERE：FP32→FP32 async 1.002×；async→FP16 cuBLAS 3.501×；cuBLAS→融合WMMA 0.105×；WMMA→CUDA更新 1.012×。小于1表示该层变慢，保留实测结果。
- GIST：FP32→FP32 async 1.001×；async→FP16 cuBLAS 3.556×；cuBLAS→融合WMMA 0.102×；WMMA→CUDA更新 1.012×。小于1表示该层变慢，保留实测结果。

|数据集|frac|v3 Recall变化范围 pp（有符号）|
|---|---:|---:|
|LAION|1.0|+0.041 至 +0.052|
|LAION|0.5|-0.014 至 +0.007|
|COHERE|1.0|-0.033 至 -0.014|
|COHERE|0.5|-0.009 至 +0.001|
|GIST|1.0|-0.150 至 -0.070|
|GIST|0.5|-0.100 至 +0.020|

## 显存

NVML请求10ms采样，取每次构建调用窗口内的进程峰值；会受采样间隔影响，并非连续时间精确峰值。Torch活跃/预留峰值独立列出，包含输入，不能等同常驻索引。原始样本与窗口保存在各run目录。

|数据集|frac|v3 NVML峰值均值 MiB|SD MiB|Torch活跃峰值均值 MiB|
|---|---:|---:|---:|---:|
|LAION|1.0|3418.00|17.32|3012.87|
|LAION|0.5|4836.67|5.77|4441.30|
|COHERE|1.0|4932.67|5.77|4529.03|
|COHERE|0.5|7090.00|17.32|6685.70|
|GIST|1.0|6055.33|15.01|5647.85|
|GIST|0.5|8756.67|5.77|8338.86|

## 外部归档比较

BASELINE_COMPARISON记录来源、SHA、精确训练配置与计时范围。Faiss GPU spherical为CPU更新/GPU分配，内部传输保留；E-means为5 epochs。历史cuVS hierarchical/balanced是100轮，不称native default20。P2-B的native default20仅有fit+predict时间，没有独立CSR时间，不能据此虚构同边界构建总耗时或加速比；单列fit_predict_only_s，GIST缺项如实保留。图中cuVS因此明确标为100轮历史路径。外部数据来自历史V100测量，不是同日交错、相同训练计算量对照。

## 交付

仅PNG：CUDA_ABLATION_BREAKDOWN.png、BUILD_TIME_COMPARISON.png。正式原始记录FORMAL_TRIALS.csv与各TRIALS.json；质量QUALITY_CHECK.csv，归档原样副本archive/。不使用polished数据，不删除不达标点。

**结论：** v3没有在全部数据集/比例/重复上通过质量门禁，不能将其宣布为已通过的替代实现。负结果与速度数据均保留；本轮未根据测试查询改选参数。

当前v3在三集两种采样比例上均慢于FP32基线。分项显示融合WMMA分配占主导，中心更新的局部提速不足以弥补；本实现不支持“融合去落盘必然更快”的结论。FP16 cuBLAS档展示了主要性能收益，但仍须逐配置核对质量门禁，不能仅依据速度替换生产实现。

GIST 的FP32异步对照也出现最大 0.090 pp 的Recall差异。该结果表明不能把全部召回变化单独归因于FP16精度；本轮未独立分离归约顺序和聚类迭代传播的影响。
