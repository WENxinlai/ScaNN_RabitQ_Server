# 第六轮：16维块布局与缓冲复用

用户2026-10-11明确同意首先验证LAION 1M、batch10000；不扩展至小batch或SIFT性能网格。单空闲V100、固定索引、独立query前10000、cosine精确GT、k10。

- 原版reference；当前接纳v5 q64/full-D/no context；v5 q32/full-D对照；新v6 q32/q64各自layout、layout+alias，共7配置。
- layout：query和candidate共享内存由行优先改成16维块优先；WMMA按原升序16维累加。
- alias：所有warp读完candidate后增加block barrier，候选缓冲复用为结果缓冲；结果消费后原barrier保护下一轮。q32/D512 50→48KiB；q64 84→80KiB。额外同步可能抵消并发收益，不预先保证加速。
- 先原历史Recall≥.90/.95/.98的top_c79/180/512消融；选择三预算均不回退且几何平均最快者。固定胜出配置重放全部44个历史预算。原版/当前版/胜出候选配对，出现回退或组间>8%波动反序复核并合并全部组。所有预算不回退才接纳，否则整条曲线保留当前v5。
- 预热2次＋3×3。QPS含预处理、全部任务准备、输出初始化、扫描、最终GPU topk，排除读取/初始H2D/GT/JIT/build/回传。单次建索引用于固定输入，不作为三次构建成绩。无新增静态缓存；不启用context。
- ID/分数/Recall一致，覆盖边界、同分、非默认stream、memcheck/racecheck/synccheck后才运行正式计时。原版及前五轮源码保留，新变体显式选择、默认reference不变。
- GPU5串行，运行前/每组核对独占并5秒监测。原始点及负结果保留。PNG only；两条曲线图与五方法汇总只更新LAION batch10000，其余复用已归档来源，不重测baseline。
