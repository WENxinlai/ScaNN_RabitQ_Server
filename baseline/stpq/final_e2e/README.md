# 最终本地三数据集 2A / 2B

协议：`baseline/stpq/FINAL_STAGE2_PROTOCOL.md`，2026-12-06已获用户确认。
代码全部位于本目录；生产文件、第三方源码和stage1下载均保持原状。

## 环境

- TCR：Torch2.6.0+cu124，新增`faiss-gpu-cu12==1.14.1.post1`（模块1.14.1）。安装采用 `pip install --no-cache-dir --no-deps faiss-gpu-cu12`，无新环境。
- cuvs_env：cuVS/pylibraft/RMM26.2.0、CuPy14.0.1；队列自动设置该环境lib路径。
- RaBitQ桥：已有cuvs_bench_env和本地静态库；构建指纹见setup/RABITQ_BUILD.json。GPU-built short codes转置为LUT16要求的簇内布局，等价于原生load_transposed，成本纳入构建。

## 队列及恢复

正式队列为独立session，SSH/编辑器断开不会终止。单卡GPU6、每方法独立进程串行；stage1保持运行。

```bash
cat /home/lwx/V100/e2e_final/stage2_local/QUEUE_STATUS.json
cat /home/lwx/V100/e2e_final/stage2_local/FAILURES.json
```

失败文件尚不存在表示当前未记录失败；不代表全部完成。每方法RESULT.json完成后写入，POINTS.json/BUILDS.json保留过程记录。
同一队列通过文件锁避免重复提交。恢复命令：

```bash
cd /home/lwx
nohup /home/lwx/.conda/envs/TCR/bin/python -u -m baseline.stpq.final_e2e.queue --gpu 6 > V100/e2e_final/stage2_local/QUEUE_RECOVERY.log 2>&1 < /dev/null &
```

恢复跳过已有RESULT；中断中的方法保留日志并重新完整测量该方法，不拼接不同索引的曲线。
2A结束生成STAGE2A_FINISHED.json；2B需setup/QUERY_READY.json数值门槛通过后接续。该门槛是实现检查，正式性能范围已经授权。

## 结果

- `partition/<dataset>/<method>/RESULT.json`：每次分区时间、峰值、轨迹、质量、输入/输出hash。Faiss全活跃峰值暂不可直接精确统计，Torch局部峰值不作为总量。
- `query/<dataset>/<method>/RESULT.json`：三次完整建库、固定第一索引的全部正/反序参数点、平均延迟及QPS。
- `PARTITION_SUMMARY.csv` / `PARTITION_QUALITY.csv` / `PARTITION_TARGET_SCAN.csv`：2A时间、质量及达标扫描量。
- `ALL_QUERY_POINTS.csv` / `BUILD_TRIALS.csv` / `QPS_RECALL.png`：2B实测汇总；未完成项不填值。
- `setup/`：安装、编译、数值门槛及源码指纹。`GPU_MONITOR.jsonl`记录外部GPU占用；采样进程显存含上下文和池，不能称活跃张量峰值。
- `.cache/e2e_final/stage2_local/`：输入副本、分区和桥接库，不上传Git。

独立重建报告：

```bash
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.final_e2e.report
```

SIFT Ours和同分区Full FP16完全共享结果，只运行一次；仍独立测E-means分区及原ScaNN+RaBitQ。
图只使用实测点，不外推或补造召回率；所有原始点留存。后台队列完成不等于质量/速度门槛全部通过，最终需检查未达标、OOM、外部GPU占用和版本一致性。

## 2026-12-07 恢复与两文本扩展

已确认协议：`baseline/stpq/FINAL_STAGE2_RECOVERY_TEXT_PROTOCOL.md`。
新启动器 `python -m baseline.stpq.final_e2e.recovery_queue --gpu 6`：
先归档并补齐 LAION/GIST Ours、E-means 四条失败链路，再对文本原生库做小规模检查，串行运行文本2A/2B，最后建立五数据集来源链接及汇总。
启动前须通过 `python -m baseline.stpq.final_e2e.recovery_correctness`；容量修复的48组测试证据仍保留在 local/setup。

- `FINAL_E2E_SCOPE=stage2_text` 将通用入口的输出/缓存切换至 stage2_text；文本输入直接 mmap/symlink 已锁定阶段一 base/test，仅读出 test GT 的 ids 为小型 npy，不复制大文件、不改下载源。
- 固定 Cohere head192/R128/local32，OpenAI head256/R64/local32；`top_c=2000` 自动使用未融合 merge+stage2，计时包含中间结果和动态分配，POINTS 的 merge_backend 显式记录。
- 1536D 原系统 pre-STPQ RaBitQ full-D 扫描需144KiB共享内存，超出V100限制；记 unsupported_dimension，不把另一个算法冒充原系统。其他原生方法若小规模正确性失败，也显式记失败并继续独立方法。
- 控制状态与监测：`V100/e2e_final/recovery_text_20261207/STATUS.json`、`GPU_MONITOR.jsonl`。文本内部进度：`stage2_text/QUEUE_STATUS.json`。
- 原失败产物在 `stage2_local/attempts/pre_recovery_20261207/`；新完整结果写回各方法 RESULT，绝不拼接旧索引的partial点。
- `five_dataset_summary/SOURCES.json` 指向每个原始 RESULT；汇总图不创建缺失结果。
