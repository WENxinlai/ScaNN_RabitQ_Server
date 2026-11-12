# LAION 图片→图片双阈值评测

用户于2026-11-12确认tau=0.85、0.90均测。后台串行队列已启动，最新状态读取`PROGRESS.md`/`PROGRESS.json`；本文件不宣称正式测量已完成。

## 固定配置

- 图片历史S900000，正式Q10000，取固定前100/1000/10000；沿用独立校准阶段生成的同一份FP32归一化副本及原始ID映射。内容重复保留，Q内重复保留，S全部保留，Q不插入S。
- tau=0.85与0.90分别评测、分别作图。每个方法/索引参数在两档间共享S索引，完整查询每次重新执行，查询答案不缓存。
- Ours：新建2000簇/100轮/seed100，cuda_cached聚类、fused量化；top_c=1/2/4/8/16/32/64，target_k=10。LAION v7_q32_prefetch与histogram路由，batch100/1000启用静态context，10000不启用。
- SemHash：复用既有skip record exact适配；USearch M=4/8/16，各扫expansion_search=64/128/256/512/1024，expansion_add=128，原候选100→1000/FP32复算保留。各配置同图原版核验flags/witness/scores。
- SemDeDup：复用固定S球面聚类、分区及中心；K=8000/4000/2000/1000/500/250/125/64/32/16/8/4/2/1，100轮/seed1234。沿用官方完整簇内矩阵和已披露Q来源屏蔽，每query路由到1个簇。按实际访问簇规模做显存预检，不足直接跳过，保留记录。
- 每阈值最多108配置，两档最多216配置；各2预热+5正式，总调用上限1512。索引构建、正确性核验、参考标签另计。
- CPU0–7/8线程；GPU方法同一V100 GPU0 UUID `GPU-b784bec4-8a6c-c644-f478-271d959a084f` 串行，SemHash为CPU并串行排队。沿用现有环境，无安装或升级。

## 计时与质量

主存已归一化FP32 Q提交到主存完整删除标记，QPS=实际Q数量/完整批处理时间。各方法原接口内的动态组织/传输/搜索/复算/判定费用纳入。初始准备/构建、索引保存/加载单列；统一归一化、GT、独立正确性检查排除。OS文件缓存采用warm策略，S和Q预加载至主存，不清空文件缓存。

查询级重复召回TP/(TP+FN)，删除精确率TP/(TP+FP)，精确率门槛99.9%；保留全部TP/FP/FN/TN，零分母N/A。质量未达门槛的原始结果仍保存，并在报告单列。90%/95%/99%召回目标取所有正式重复均达到目标且精确率合格的最快实测配置，未达注明。

先对完整900K S穷举正式Q的最大相似度，TF32关闭；两档阈值附近±1e-4及固定32条抽查做FP64全库核验。参考标签共用。`REFERENCE.csv`保存query原行ID、分数、S原行匹配对象、两档删除标记；`DATA.json`记录缓存哈希及各batch正例数。

小规模512维验证通过后再启动正式网格。Ours每个正式配置与reference候选ID/近似分数/删除标记对照；SemHash每个配置与同图原版对照；SemDeDup每配置第一轮与FP64同簇S精确比较，并验证静态缓存未改写。验证耗时独立于性能样本。

## 后台、产物与复现

`LAUNCH.json`记录独立session PID和命令，标准输入断开，输出重定向，客户端断联后继续运行。缓存目录`.cache/semantic_dedup_incremental/20261112_laion_image_dual_tau_v1/`保存日志、索引和进程记录；队列互斥锁避免重复启动。失败停止并保存错误，恢复前检查，已完成任务可跳过，未完成任务不会静默覆盖。

- `LOCK.json`、`OFFICIAL_SOURCES.json`锁定参数和源码哈希。
- `WORKTREE_SOURCE.patch.gz`记录运行前已有核心文件修改；`LOCAL_SOURCE_SNAPSHOT/`只保存必要本地未跟踪辅助实现。保留原工作区修改，不把它们直接纳入本任务提交。第三方完整源码与原始向量均不上传。
- 各job的`RESULTS.json`记录环境、构建/内存、计时、质量及审计，`*.csv.gz`保存逐次query删除标记、参考标记和可用分数/witness；SemDeDup原接口仅返回最大值，无witness时标为-1。S witness为局部ID，可用DATA中的映射追溯原始行。
- `RSS.jsonl`、`GPU.jsonl`采样内存及进程；内存峰值包含构建与正确性检查，不能称为纯查询峰值。
- 队列结束自动生成`CONFIGURATIONS.csv`、`BEST_TARGETS.csv`、`MEMORY_COST.csv`、`SKIPPED.csv`、`FINAL_AUDIT.json`，以及`QPS_RECALL_tau85.png`/`QPS_RECALL_tau90.png`。使用实测点和耗时IQR，纵轴10的幂，无补点/外推。未结束前这些文件可能尚不存在。
- 最终自动同步仅本运行目录；如已有其他暂存修改则停止自动Git同步并记录原因。启动阶段代码与项目记忆另行提交。

复启队列命令（先核查现有PID）：`/home/lwx/.conda/envs/TCR/bin/python -B -m baseline.dedup_extensions.laion_image_run --run /home/lwx/V100/semantic_dedup_incremental/20261112_laion_image_dual_tau_v1 --action queue`。执行需要继承GPU/外部进程访问权限，工作目录`/home/lwx`。

限制：数据为同一图片向量文件随机划分，具体编码器生成来源仍缺证据；阈值定义向量重复，未作人工图像语义标注。每配置重复同一批用于计时，IQR不表示跨数据集抽样不确定性。CPU与GPU方法的硬件差异需随结果披露。
