# 索引构建成本比较

用户于 2026-11-18 确认六方法、三数据集各1M、每项三次 fresh build。协议与环境审计：`V100/index_build_comparison/20261118_setup/`；正式输出：`V100/index_build_comparison/20261118_formal_v1/`；大型中间文件：`.cache/index_build_comparison/20261118_formal_v1/`。

## 实现

- `prepare.py`：复用历史 cosine ANNS 数据来源、验证完整 base/query 哈希，生成统一 FP32 输入；不读取索引缓存。
- `worker.py`：独立构建、同步计时、计时外检查。每个进程只构建一个索引。
- `rabitq_build.cu` / `compile_rabitq.py`：链接已有 `libivf_rabitq.a`，从设备输入调用原实现；单列设备分配/上传和完整构建。不修改 cuVS 源码、不替换聚类或量化。
- `queue.py`：串行小规模门槛和正式54项任务；后台独立session；断线不会向队列发送终端挂断。出错保留日志并停止，完成项可恢复跳过。
- `report.py`：仅汇总完整、无外部同卡GPU进程记录的三次结果；原生API时间和CPU输入准备时间分别报告，缺失数据不填零。

## 计时细节

`native_build_s`：cuVS/ScaNN/SemHash 的原生构建调用，NeMo 为官方 KMeansStage 流水线（含必需内部IO）。cuVS 输入已在GPU；CPU方法输入位于CPU。

`host_to_ready_s`：归一化CPU embedding已准备好、运行时已初始化，从该状态到查询/去重准备完成；cuVS包含设备分配和上传，SemHash包含记录ID准备，NeMo包含Parquet生成、官方聚类与分区、CPU历史分区布局、GPU中心路由器。NeMo Ray集群启动独立报告，另给出包含启动的 `cold_host_to_ready_s`。官方 `pipeline.run` 内部actor创建/清理及 `ray.shutdown` 包含在原生调用时间中；调用外的显式 `client.stop`、临时文件清理、保存检查点、指纹和输出有效性审计不计构建。

GPU同步位于计时边界。IVF-Flat安装版本没有公开Python行数属性，计时外通过序列化头核验实际行数，并立即移除本次审计快照；IVF-PQ、ScaNN、SemHash、IVF-RaBitQ直接读取规模，NeMo验证完整ID分区覆盖。小批查询只验证有效ID、行内无重复及有限分数，不表示已达到某个Recall。

NeMo作为去重准备单列。SemHash本轮M16，旧部分曲线M4；NeMo本轮K2000，旧部分曲线K64。三次构建耗时不能直接配对这些其他配置的查询曲线。CPU并发限定8逻辑核，其余GPU单卡。

## 操作

环境与GPU由 `run.sh` 设置。正式启动前须有用户确认的 `LOCK.json`、`DATA.json`、编译记录和源码指纹，重查GPU可用性。

```bash
# 环境/数据准备不包含构建性能测量
/home/lwx/.conda/envs/TCR/bin/python -B -m baseline.index_build_comparison.prepare
/home/lwx/.conda/envs/TCR/bin/python -B -m baseline.index_build_comparison.compile_rabitq
# 小规模门槛；通过后正式队列会跳过这些成功检查
/home/lwx/.conda/envs/TCR/bin/python -B -m baseline.index_build_comparison.queue --smoke-only
# 正式队列（实际由Popen(start_new_session=True)启动，stdin=DEVNULL，输出到日志）
/home/lwx/.conda/envs/TCR/bin/python -B -u -m baseline.index_build_comparison.queue
```

查看 `PROGRESS.json`、`QUEUE_PROCESS.json`、`logs/`、`jobs/`、`SUMMARY.csv` 和 `REPORT.md`。禁止在已有失败目录直接覆盖结果；应先归档失败日志/源版本，定位原因后恢复。不要同时启动两个队列，文件锁会拒绝重复运行。
