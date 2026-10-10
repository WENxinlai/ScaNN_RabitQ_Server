# 第二轮查询优化协议与执行状态

用户已确认LAION/SIFT各1M；两个数据集分开、独立进程串行，避免同一卡并发OOM。独立query前1000/10000、cosine精确GT、k10；原版和所有后端共享同一索引。

- 诊断预算：历史Recall≥.90/.95/.98对应top_c；reference、tile64、tile16/32，128线程，full-D/D128，SIFT仅full-D。
- 固定每个batch的诊断胜出配置后，重放全部历史top_c；缓存开关在同一诊断预算消融。原始失败、波动及复测计时保留。
- 预热2次＋3组×3次，主QPS为cast/pad/rotation实测均值加完整pipeline均值。所有query相关准备、扫描和GPU最终top-k计入；读取、初始传输、GT、JIT、构建排除。
- 静态context准备成本和字节单列，属于build/load额外成本；索引准备一次不当作三次fresh-build成绩。
- 每组正式计时前后检查GPU其他进程，出现竞争则停止并保留部分结果。其他baseline不重测，T2I保留历史数据。

## 已完成

- 独立tile16/32后端、扫描内部诊断、显式静态context和串行执行器；默认reference保留。
- sm70编译通过；GPU2在其他任务运行时做小规模正确性验证（非性能测量）：340项通过；memcheck 340项通过、0 errors。
- `shared_gpu_validation/VALIDATION.json`绑定源码与日志哈希。GPU竞争不用于评判速度；这些检查只验证输出及内存安全。

## 待完成

正式LAION/SIFT百万规模QPS–Recall。队列等连续三次采样空闲后，只启动一个数据集进程，前一个退出并释放显存才启动下一个。状态见`QUEUE.json`。`QUEUE_initial_wait.json`保留初次等待记录；更换等待器以复用已通过的验证，并未取消或重跑已有性能结果。

完成两份JSON后运行：

```bash
/home/lwx/.conda/envs/TCR/bin/python draw/draw_query_round2.py --results /home/lwx/V100/query_optimization/20261009_tiles
```

绘图器只接受完成且正确性通过的测量，生成原版/新版两线图和五方法图。当前没有第二轮速度结论。
