# LAION CPU 分区质量扩展（已确认）

用户于2026-12-01确认“OK,继续落地”。沿用T2I/SIFT已确认CPU分区比较，单独新增LAION，不修改运行中队列的锁定源码。

## 数据与参数

- LAION归一化FP32，1M×512图片base、独立文本query前1000/10000，复用同输入指纹的cosine精确GT，k=10。这是ANNS跨模态查询，区别于此前900K图片历史库的语义去重数据划分。
- K=2000、全量base训练、seed=100；官方ScaNN 1.4.2普通/球面/AVQ，最多100轮。AVQ η=0.01×511/0.99=5.161616…，关闭AH/SOAR/中心量化/精排。
- Balanced k-Means Revisited：复用已锁定官方源码与桥接库，iter=100/maxdiff=1、关闭簇对交换，原生FP64及单线程执行；记录实际迭代数与均衡程度。
- 普通ScaNN中心＋Faiss惩罚分配：中心固定，alpha=.03、20轮、maxk=100；单列后处理成本和加上普通分区的总准备成本。参数保持一致，不针对数据集调参。
- 原生初始化/停止条件保留；同seed不意味着跨库相同初始中心。

## 计量

每种新分区准备一次；8个CPU逻辑核、独立进程串行。时间从CPU输入到分区/原生搜索器就绪，包含必要转换与准备，排除文件IO、导入/编译、质量审计。ScaNN官方准备耗时包含搜索器准备，不称纯聚类时间。记录进程生命周期及500ms采样RSS峰值，范围包含加载与审计，不称精确构建峰值。

共同FP32内积选簇，25档top_c：8/12/16/20/24/28/32/40/48/56/64/80/96/112/128/160/192/224/256/320/384/448/512/768/1024。测候选覆盖率@10、候选内FP32 Recall、平均/p95实际扫描量和簇大小；本轮不测QPS。共同质量评估器与T2I/SIFT相同，全库top1024质量oracle不足10个有效候选时退回完整候选打分。

## 执行与产物

512维小规模检查通过后提交后台。LAION队列等待`20261201_cpu_expanded_v1`完成并释放锁，整个LAION运行期间持有前置队列锁，防止同核重叠；前置队列异常退出则记录blocked并停止，不自动忽略失败。

运行：`python -m baseline.partition_ablation.cpu_laion.queue`。ScaNN/质量/报告使用`cuvs_env`；Faiss使用`.venvs/semdedup_sift_20261111`；各方法环境沿用原实验。

结果：`V100/partition_ablation/20261201_cpu_laion_v1/`；缓存：`.cache/partition_ablation/20261201_cpu_laion_v1/`。10个build/quality任务，完成后共250质量点，保存完整邻居输出与分区到忽略的cache。自动生成REPORT、ALL_POINTS、COVERAGE_SCAN/COVERAGE_CLUSTERS两张PNG及FINAL_AUDIT。覆盖率图横轴coverage、纵轴mean scanned vectors。部分结果标注pending；历史结果保留。

该目录worker/summary/queue以原cpu_expanded实现作隔离快照，避免改动当前正式任务的源码SHA；量化、GPU查询及其它baseline不在此轮范围。

## 用户修订：取消Revisited，立即运行其余四项

用户明确要求“Revisited这么久就算了不测了，让LAION的ScaNN三配置和Faiss分配使用另一组空闲CPU核先运行”。本修订覆盖上文的五方法范围和前置等待：

- 取消三个数据集的Revisited正式测试；已启动的T2I构建中止，不计作已完成构建时间，不输出质量结论。其余已完成数据保留。
- LAION只保留普通/球面/AVQ/Faiss后处理，8个build/quality任务，共200质量点。
- 取消前置队列依赖，使用检查时空闲的CPU逻辑核8,9,10,11,13,15,16,19，各属不同物理核且其超线程兄弟核当时负载较低；四方法仍独立进程串行。
- 输入、GT、参数、计时和25档预算保持已确认口径。旧等待队列启动记录和源码锁保存在attempts/before_revisited_cancellation；新执行重新锁定源码。
