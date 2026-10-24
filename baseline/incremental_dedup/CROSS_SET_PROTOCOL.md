# 原始 query 的 Q→S 去重：Ours 重评测（2026-10-24）

用户已明确每条Q只与固定S查重、Q1不参与Q2判定，并要求先重跑Ours三数据集和重绘QPS—去重召回率图。
本轮沿用既有确认的阈值、搜索参数、精度与计时，仅取消Q的批内去重；旧结果全部保留。

## 数据及阈值决定

历史S沿用原base前1M，既有归一化FP32数组及文件SHA核验。Q直接读取原query文件，
使用PCG64(100)已冻结且与校准集隔离的测试ID池，按原始行号升序取前缀。
Q内部的相同/近似内容均保留；不插入S，不选择正例或负例来填满批次。

|数据|原始校准量|测试候选池|实际batch|tau|原始校准Q正例|
|---|---:|---:|---|---:|---:|
|LAION|10000|990448|100/1000/10000|.35|5474/10000，54.74%|
|T2I|10000|90000|100/1000/10000|.55|1993/10000，19.93%|
|SIFT|2000|8000|100/1000|.95|543/2000，27.15%|

阈值复核只读取已保存的独立校准完整S最大相似度，使用原始Q而非批内去重后的子集。
三组正负例均充足，保持tau有利于观察Q口径变化；本轮不新增阈值性能扫描。
距tau<=1e-4的校准Q分别40/11/5条；已有精确参考做过阈值附近完整S FP64复核。
上述tau定义向量匹配任务；人工语义重复有效性尚未标注验证。

LAION历史图片/query文本，T2I沿用原base/query跨模态文件，SIFT为向量系统测试。
LAION原始Q足够组成10000；SIFT独立测试池只有8000，本轮保留100/1000。
较小batch使用最大batch的嵌套前缀，报告实际正例比例和计数。

## 参考与计算

每条Q与完整S分块FP32穷举，关闭TF32/AMP；距tau<=1e-4的Q完整S FP64重算，另32条FP64抽查。
原始FP32向量常驻GPU，主存副本保留并报告内存费用。
Ours为每个S新建一次K2000/seed100/max_iters100索引；cuda_cached+fused，既有构建选项不变。
后续复用索引和静态context，target_k=10，top_c=1/2/4/8/16/32/64，共56配置。
显式开启histogram路由，LAION v7_q32_prefetch（100/1000有context、10000无），
T2I v6_q32_alias无context，SIFT v9_q32_t64有context；默认reference路径保留。
先过滤非法候选ID，再用归一化FP32原向量复算，任一候选达到tau就删除该Q。
各batch/top_c都核对优化与reference的ID、分数和删除标记，特别包含LAION10000。

## 计时、质量、运行

单张空闲V100、三数据集独立进程串行，首选原GPU0；开始前确认空闲、记录UUID和进程采样。
计时连续包围“主存归一化FP32 Q→主存完整删除标记”，含传输、查询准备、扫描、汇总、原向量复算和回传。
排除向量生成、标签生成；构建/加载/静态缓存/JIT准备单列。每配置2预热+5正式，报告中位数和IQR。
QPS=实际Q条数/完整每批耗时；重复召回TP/(TP+FN)，精确率TP/(TP+FP)，零分母N/A。
精确率门槛99.9%；90/95/99%目标只选择5次均达标的最快配置。全部计数和未达标结果保留。
累计成本为初始准备加固定Q的1至5次重复请求，不声称测试了不同到达批次。

独立后台入口：`bash baseline/incremental_dedup/run.sh 0 prepare -B -m baseline.incremental_dedup.cross_set --run V100/semantic_dedup_incremental/20261024_cross_set_ours_v1 --gpu 0`。
启动时使用nohup+setsid及stdin=/dev/null、文件日志；STATUS.json记录PID、阶段及心跳。
只接受新运行目录，失败记录保留。新QPS_RECALL.png/TIME_RECALL.png按三数据集展示，同一GPU结果。
旧NeMo曲线不混入本轮原始Q图。大向量/索引只保留在忽略缓存，源码SHA及小型结果按项目Git流程同步。

## SIFT 全部 10000 条 query 补测（2026-10-24）

用户明确要求直接使用SIFT全部10000条query，不再为这一批预留校准集。
补测使用原文件ID 0..9999各一次，固定tau=.95，无批内去重；包含此前校准的2000条，记录该重叠且不重新选择阈值。
历史S仍为1M；完整S精确参考、FP64核验、top_c七档、target_k10、2预热+5次和主存到主存计时均沿用。
SIFT大batch显式沿用已接纳的scan_v8_q64_prefetch、histogram及静态context，逐档与reference核对。
使用原GPU0独立后台执行，仅补测这7个配置；原三数据集56个配置保留。
新图合并原运行与补测，通过REPORT_SOURCES.json记录来源及哈希，所有63配置重新审计；SIFT100/1000的ID顺序仍沿用此前独立池。
结果目录：`V100/semantic_dedup_incremental/20261024_sift_full10k_v1/`。
入口：`bash baseline/incremental_dedup/run.sh 0 prepare -B -m baseline.incremental_dedup.sift_full_query --run V100/semantic_dedup_incremental/20261024_sift_full10k_v1 --original V100/semantic_dedup_incremental/20261024_cross_set_ours_v1`。
