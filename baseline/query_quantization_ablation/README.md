# FP16 候选读取与 RaBitQ 查询消融

批准范围和解释边界见 [PROTOCOL.md](PROTOCOL.md)。原查询 kernel、量化实现和历史实验均保留。

- `generate.py`：从已接纳的 v6/v8/v9 kernel 生成三个独立 FP16 CUDA 控制版本。`DERIVATION.json` 记录源文件和派生文件 SHA；源差异仅为候选类型/加载、评分及对应类型检查。
- `layout_fp16.cu`：T2I 两个 batch，q32/128线程/共享内存分块与复用。
- `twowarp_fp16.cu`：SIFT batch1000，q32/64线程/寄存器预取。
- `prefetch_fp16.cu`：SIFT batch10000，q64/128线程/寄存器预取。
- `pipeline.py`：同分区两种表示的准备、完整查询与固定候选扫描；FP16直接计算归一化原向量内积，量化调用原生产kernel。
- `validate.py`：独立FP16输入参考、top10同分检查、生产量化重放比对及空簇/尾块检查。
- `worker.py`：每数据集两个batch、25档预算、正反序计时与质量核验、独立阶段诊断。
- `suite.py` / `launch.py`：后台串行、GPU干扰监测、源码锁定，连接断开不影响队列。
- `summarize.py`：原始点汇总、相同召回门槛选择、图表与最终审计。

执行环境为 `/home/lwx/.conda/envs/TCR`，`PATH` 包含其 `bin`，CUDA架构为7.0。先在空闲卡执行正确性验证，之后运行 `python -m baseline.query_quantization_ablation.launch`。本次固定GPU1；启动器写入PID和GPU UUID，切勿在已有队列运行时重复启动。正式结果已存在时拒绝覆盖；恢复前保留失败日志和部分结果。

结果目录：`/home/lwx/V100/rabitq_comparison/20261124_query_fp16_ablation_v1/`。`PROGRESS.json` 为队列状态，`SIFT.json`、`T2I.json` 为逐点记录，`REPORT.md` 与 `SUMMARY.json` 在全部完成后生成。输入与GT先核对内容哈希；数据库和索引缓存不上传Git。

本次FP16控制保留与量化相同的Tensor Core计算/数据共享结构，避免将普通PyTorch实现的开销误认为量化收益。两者搜索精度允许不同；以相同Recall下的实测QPS评价完整效果。同候选扫描对照用于机制解释，不能代替完整QPS。
