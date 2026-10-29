# T2I 百万规模验证进度

本文件记录2026-10-29首次正式尝试结束时的进度快照：已启动正式测量，尚未完成全网格。后续实时状态优先查看`QUEUE_STATUS.json`；成功后的`RESULT_POINTER.json`指向最终产物。完整协议：`baseline/hitcher_adapter/FORMAL_PROTOCOL.md`。

## 已完成

- 新增host-to-host计时入口，先通过28项小规模输出验证；计时包含上传/动态任务准备/评分/局部及最终top-k/合并/回传。
- T2I 1M base与独立前10K query的归一化数据及cosine GT指纹与历史一致。
- Hitcher索引完成并持久化：CPU训练14.894s、分配6.321s、布局0.347s、写出0.582s，总准备22.184s。之后复用该缓存，不重建。
- Ours完整50配置完成，索引七张量与P0一致；本次索引准备11.667s，额外拷回并保存缓存0.387s。这是单次准备记录。
- Hitcher小batch已完成nprobe=1/2/4/8/16/32/64，共7个有效配置；nprobe32/64的Recall@10分别为0.9004/0.9473。原始数据在formal_002，尚不作完整性能优势结论。

## 未完成原因与续跑

GPU2在nprobe128配置运行过程中出现其他进程，监控将该配置排除。此前Ours及7个Hitcher配置的进程监控通过。当前所有GPU均有其他进程驻留；继续保持同卡、同CPU亲和性、相同索引和查询实现，等待GPU2的独占窗口。

`queue.py`保留有效点，仅补剩余15个配置；若再次遭遇GPU竞争，自动归档该次尝试并续跑。最多等待12小时。源码/索引指纹变化或其他错误会停止并记录原因，避免静默换实现。实际状态以`QUEUE_STATUS.json`及其current_run目录中的`WAIT.json`、`STATUS.json`为准。

完成后自动生成`RESULT_POINTER.json`，指向最终报告及`QPS_RECALL_OURS_HITCHER.png`，并按既有Git授权提交、推送结果。图仅连接实测点，旧GPU-only曲线保留。后台同步结果记录在`.cache/hitcher_1m/T2I/GIT_SYNC.json`。

## 持久化文件

- Hitcher索引：`.cache/hitcher_1m/T2I/hitcher_n1000.index/.id/.vec`；构建和文件SHA见`hitcher_index_manifest.json`。
- Ours索引：`.cache/hitcher_1m/T2I/ours_p0.pt`。
- 每次原始ID/分数：`.cache/hitcher_1m/T2I/ours_outputs/`及`hitcher_outputs/`。
- 首次环境失败保留在formal_001；修复Conda PATH/CUDA_HOME后继续。formal_002保存有效点和受GPU竞争影响的日志；续跑从formal_003开始，继承映射可审计。
