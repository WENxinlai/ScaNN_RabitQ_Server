# 高维文本阶段1后台任务

本轮仅离线质量定参，协议 `FINAL_STAGE1_PROTOCOL.md`。根目录生产代码保持原状；不开展阶段2和新QPS比较。

数据源与工作区：

- Cohere English Wikipedia 768D、OpenAI-ArXiv 1536D，Big-ANN公开fbin源文件前1.03M行。
- 每份随机拆分1M base、10K validation、10K test，seed100，精确归一化向量跨集去重；保留base内部重复。剩余源行补足过滤掉的query。
- `.cache/e2e_final/stage1/{COHERE,OPENAI}/`：源片段、标准化向量、源行ID、分区/PCA和GT。均不上传Git。
- `V100/e2e_final/stage1_new_datasets/`：日志、进度、输入审计、CSV和汇总报告。

后台进程使用 `subprocess.Popen(..., start_new_session=True)` 脱离终端，stdout/stderr写日志。下载按16MiB提交检查点并验证HTTP Range/ETag；评估每个Dhead保存检查点。网络暂时故障时在直连和环境代理之间切换，持续退避重试，最长单次退避60秒，状态记录在DOWNLOAD_PROGRESS.json；源文件版本/Range不匹配、不可恢复HTTP错误或本地文件写入失败仍停止。下载器有文件锁，避免重复进程同时写入。评估进程退出后不会静默跳过失败，错误保存在QUEUE_STATUS.json/ERROR.json。

查看进度：

```bash
cat /home/lwx/V100/e2e_final/stage1_new_datasets/QUEUE_STATUS.json
tail -n 8 /home/lwx/V100/e2e_final/stage1_new_datasets/DOWNLOAD.log
cat /home/lwx/V100/e2e_final/stage1_new_datasets/COHERE/PROGRESS.json
cat /home/lwx/V100/e2e_final/stage1_new_datasets/OPENAI/PROGRESS.json
```

任务顺序：后台下载准备两份数据；评估队列等待Cohere准备好后，选择空闲≥30,000MiB且GPU利用率0的卡；随后OpenAI使用同一卡、独立进程，若显卡被其他任务占用则等待。仅一项GPU评估同时执行。下载CPU任务可以与Cohere评估重叠。

若异常退出，先检查日志并确认旧进程已结束。使用同一脚本恢复：

```bash
/home/lwx/.conda/envs/TCR/bin/python -u baseline/stpq/prepare_text_stage1.py
/home/lwx/.conda/envs/TCR/bin/python -u baseline/stpq/run_final_stage1.py
```

再次后台启动时使用独立session并更新DOWNLOAD_PID/QUEUE_PID。不要并发启动两个下载器；评估队列有flock互斥。若源代码或输入改变，INPUT_LOCK会拒绝混用旧检查点，应先归档旧任务再重新运行。

每数据集VALIDATION.csv共128行；在全部top_c和两个query前缀均满足delta≤.003时，按最小Dhead、最小R、最小local_k选择。SELECTION.json先冻结，再运行独立test；若验证未达标则NO-GO并保留全部验证点。TEST.csv为冻结配置8个点。最终RESULT.json和总REPORT.md区分验证门槛、独立测试门槛和绝对Recall≥.95。

必要索引字节包括head、分组8bit尾码/half尺度、ID、offset、FP32中心和PCA矩阵；此处是存储模型。中间临时解码张量只服务离线验证，不代表后续CUDA索引常驻量。维度比D/Dhead为理论值，本轮不产生QPS结论。
