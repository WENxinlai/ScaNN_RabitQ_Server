# CPU balanced及SIFT扩展：已确认范围

2026-12-01用户回复“同意，按此范围补测”。新结果`V100/partition_ablation/20261201_cpu_expanded_v1/`；数据/索引缓存`.cache/partition_ablation/20261201_cpu_expanded_v1/`。不覆盖既有CPU/GPU正式结果。本轮质量实验，不测QPS。

## 输入与方法

T2I 1M×200、SIFT 1M×128，归一化FP32、K2000，base-only训练。8个CPU逻辑核亲和限制，独立进程串行，各新配置一次。使用原生初始化与停止，seed100不能表示不同库共享初始中心。

1. 官方ScaNN1.4.2普通、球面、AVQ；复用已审计CPU适配器。T2I复用保存分区；SIFT全量base训练、最多100轮、关闭AH/SOAR/精排/中心量化。AVQ η=.01×(D−1)/.99，T2I2.010101、SIFT1.282828。
2. Balanced k-Means Revisited官方源码提交`8b64326b262d657ac76ef42ec45ef54972eb9fd0`。原生iter=100、maxdiff=1、seed100，partlyRemainingFraction=.15、useFunctionIter=true；switchPostp=0关闭所有簇对交换后处理。原生实现逐样本在线更新、FP64计算、主要单线程。原生循环在numIter>maxIter时退出，可能报告101轮，照实保留。不把未达maxdiff目标的输出称为严格均衡。
3. 普通ScaNN中心＋Faiss惩罚分配，辅助源固定Faiss提交`ee640eefc8a46e241d0d374c23ff5e4d90ce6ce7`。alpha=.03、num_iter20、maxk100，中心保持不变。保留所得标签，不重新按最近中心覆盖它们；不称完整balanced KMeans重新训练。

Revisited以C ABI直接接收FP32内存，调用未修改的官方initialize/run并导出对应原生ID的中心/标签。官方getLabels按中心首坐标重新编号，而writeCentroids保留原顺序，不能直接混用；适配器使用同一原生编号，已与官方CLI重编号后核对。适配器释放上游未释放的bestAssignment数组，不修改算法。输出中心转FP32用于统一路由。

## 计时与内存

ScaNN：CPU输入到官方FP32搜索器就绪，包含分区/分配/搜索器准备；沿用上一轮称“准备时间”，不冒充纯聚类。Revisited：包含输出数组分配、FP32到原生FP64容器转换、初始化、迭代、输出中心转换/标签导出与销毁。Faiss：仅惩罚分配耗时另列，加普通分区准备时间得到整链成本。排除文件IO、导入/编译、质量审计；保存分区计时外执行。所有耗时为一次观察值。

记录进程生命周期ru_maxrss以及外部500ms采样RSS峰值，包含输入加载与审计，明确标记作用范围；不作为精确的原生构建阶段分配峰值。Revisited每轮工作量大，不修改算法以缩短运行时间，长任务使用独立session后台队列。

## 统一质量口径

独立query前1000/10000，同源cosine精确GT/k10，25档top_c=8/12/16/20/24/28/32/40/48/56/64/80/96/112/128/160/192/224/256/320/384/448/512/768/1024。

统一FP32 q×center内积选簇，同分中心按ID稳定排序；保存真实成员分配。统计候选覆盖率、候选内FP32最终Recall、平均/p95扫描量、簇大小分布。候选精确top10复用全库FP32 top1024 oracle：候选内至少包含10个oracle成员即可确定其top10，不足时扫描该完整候选集合。GT并列导致Recall和coverage差值保留；本轮不将oracle执行时间当作ANN查询速度。

T2I原CPU三分区直接复用；原GPU四分区repeat0也交给同一个FP32评估器重算质量，CPU/GPU来源分列，不比较查询速度。SIFT新增CPU五方法，不隐式扩展GPU训练。

图：coverage–scan横轴Candidate coverage@10，纵轴Mean scanned vectors per query；另出相同top_c覆盖率图和表。仅PNG，保留原始点。未完成方法标记pending，部分结果图显式标注Partial。

## 接入验证与已知边界

- Revisited512×128/K8：与官方CLI在同seed/迭代/无交换下标签一致；导出中心与成员均值核对通过。
- Faiss512×128/K8：惩罚更新与独立直接L2距离参考标签一致，中心不变。现有Faiss1.9.0运行固定新版纯Python辅助函数；该路径无需scipy，模块打印缺scipy提示不影响惩罚函数。
- ScaNN2048×128/K8：三配置导出分区FP32查询与官方2/8簇查询一致。初始512×128测试中spherical在1条query的2簇路由出现官方搜索与导出中心排序不同，已保存诊断；全8簇一致。正式质量实验始终显式采用共同FP32路由，不能宣称所有小规模/所有预算与官方原生搜索行为逐位一致。
- 不为了扩大ScaNN优势调参；strict balanced、固定中心软均衡、cuVS层次均衡分别命名。均衡程度、准备成本和覆盖率同时报告。

## 环境与运行

ScaNN/质量/汇总：`.conda/envs/cuvs_env/bin/python`，其lib加入LD_LIBRARY_PATH。Faiss后处理：`.venvs/semdedup_sift_20261111/bin/python`。Revisited桥接用g++ -O3 -std=c++11 -shared -fPIC编译，第三方源码和二进制仅保存在.cache；固定提交与文件SHA记录SOURCE_LOCK.json。

后台入口：`python -m baseline.partition_ablation.cpu_expanded.queue`。PROGRESS.json记录正在执行的任务；logs、jobs保留日志、返回码及RSS采样；REPORT.md/ALL_POINTS.json随完成任务更新。优先完成ScaNN与Faiss分支，再运行较慢的Revisited。
