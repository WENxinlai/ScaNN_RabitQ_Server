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

## 正式评测已完成（2026-10-10）

GPU2稳定空闲后，LAION和SIFT先后完成，独立进程严格串行，见`QUEUE.json`。LAION各44预算、SIFT各25预算，batch1000/10000。SIFT小batch初选tile16在高预算回退，随后同一GPU、同一索引以已批准tile64＋context补跑全部25预算，见`SIFT_B1000_FALLBACK.json`；最终采用完整补测曲线与配对原版，不拼接配置。原始未通过候选记录保留。

最终四组全部返回ID、分数、Recall与reference一致，全部预算QPS更高。独立审计检查了源码/历史/索引哈希、QPS算术、完整预算、串行执行与GPU监测。340项正确性和memcheck 0 errors保持；静态context成本单列。详细结果与相对首轮的限制见`REPORT.md`。

`QUEUE_initial_wait.json`保留初次等待记录。当前队列已完成，后续不要重复启动覆盖既有正式结果。

复现审计与图表：

```bash
python3 baseline/validate_query_round2.py --results /home/lwx/V100/query_optimization/20261009_tiles
/home/lwx/.conda/envs/TCR/bin/python draw/draw_query_round2.py --results /home/lwx/V100/query_optimization/20261009_tiles
```

生成`QPS_RECALL_BEFORE_AFTER.png`和`QPS_RECALL_5METHODS.png`，保留所有历史图，无PDF。T2I及其他baseline沿用历史测量。
