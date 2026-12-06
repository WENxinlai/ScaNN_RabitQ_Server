# W1 分区选型：已确认协议

用户于本轮明确同意48配置固定轮数网格。

- SIFT 1M×128、LAION 990448×512 image base＋严格隔离10K image query、GIST 1M×960＋1K query；复用cuda_v2的归一化数据和精确cosine GT，K2000、seed100，TCR环境，单空闲V100串行独立进程。
- 每数据集 frac=.5/1：球面20轮各1配置；球面15轮＋CG3精修3轮，T=.02/.05/.1/.2/.4/.6/.8，各7配置。共48配置，预热1次＋正式3次；固定轮数，关闭早停。
- 初始中心和子采样沿用trainer.fit的base-only seed100排列，零方向不选为初始中心。相同frac共享训练样本；跨frac采用同一初始中心。
- 球面对照最终按内积一次全量分配；CG3最终按对应T各向异性损失一次全量分配。新球面对照区别于e2e中的warm20/refine0（后者最终是各向异性分配）。保留GIST10条零向量及已有约定。
- 计入抽样、预计算、工作区、全部训练、最终分配、倒排整理与同步；排除IO/共同归一化/H2D/JIT/量化/查询质量审计。分区同步wall-clock报告3次均值、样本标准差与原始值；train/final_assign/organize分列。
- 建库峰值为PyTorch活跃显存（含GPU输入），记录reserved及增量峰值；质量查询张量与FP16布局在测量后分配并释放，不混入下一次构建。每配置独立进程。
- 三次正式分区均评估：统一FP32内积选簇、全维FP16无量化扫描、k10、top_c32/48/64/96。SIFT/LAION query前1K及10K；GIST1K。不计QPS。报告候选覆盖率与最终Recall、mean/p95扫描量、CV/max/empty。
- 目标扫描量从四档实际点选最小达标者，.95（GIST另.90）；未达标不插值。各次重复单独达标后再平均。
- 真实GT Top10相似度均值/中位数/分位数及实际η统计在审计阶段输出，不参与训练。小T下η可小于1，照实报告且不裁剪。
- 固定seed的3次重复刻画计时/原子归约波动，不等于3个独立seed。T选择为探索性扫描，不宣称独立测试集泛化。
- correctness门槛：低/高η算子与FP64显式求解对齐、CG目标下降、零向量/空簇、固定训练轮数、最终分配FP64抽样审计。CG3误差不要求逐位等于Cholesky。
- 每次实际中心/标签保存到`.cache/partition_opt/t_sweep/`并记录hash，不上传。结果CSV/JSON/Markdown/PNG存`V100/partition_opt/t_sweep/`；后台入口`python -m baseline.partition_opt.t_sweep queue --gpu 6`，支持已完成配置续跑及源码hash锁。

验收：按同frac球面对照报告各T全预算Recall差、目标扫描量、速度和均衡。SIFT同时引用上一轮Full CV/max/empty以及<2秒目标。不能将某个最优测点称为全预算稳定优势。新文档中的推测（如T=.1是退化原因）待本轮数据验证。
