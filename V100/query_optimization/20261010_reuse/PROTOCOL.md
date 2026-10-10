# 第四轮查询优化协议（2026-10-10，用户已确认）

用户回复：同意，LAION/SIFT串行验证。

- LAION/SIFT 各 1M base，单张空闲 V100，两个数据集独立进程严格串行；不在同一卡并行驻留两个数据集。固定相同索引，七个索引张量哈希必须与 P0 对应数据集一致。
- 独立 query 文件前 1000/10000 条、精确 cosine GT、k=10；继承第三轮 tile、D 分块与 context 开关：LAION1000 q32/D128/context，LAION10000 q64/full-D/no-context，SIFT 两个 batch q64/full-D/context。
- 比较 reference、第三轮、query 共享内存复用＋末尾同步精简、协作评分、两者组合。复用变体只在 LAION1000 的 D128 场景测试；full-D 已复用 query，跳过重复配置。CUDA 线程数保持 128。
- 先使用历史 Recall≥.90/.95/.98 对应最快实测 top_c，独立比较每项开关；选择各诊断预算都不回退、几何平均吞吐最高的配置，再固定该配置重放全部历史 top_c。若任何完整预算回退，则整条曲线保留第三轮，不能逐点拼接最快变体。
- 预热 2 次＋3组×3次平均；主口径沿用单独测量 cast/pad/rotation 加完整 pipeline。计入 query 预处理、任务准备、扫描与最终 GPU top-k；排除 IO/归一化/初始 H2D/D2H/GT/JIT/构建。context 静态准备单列，属于 build/load，不能算免费新增计算。
- 出现计时组差异 >8% 或候选较第三轮回退，反序复测所有配对配置，保留初测和复测的全部计时组，合并平均，不只取最快组。
- 原始候选、升序 16 维 WMMA 累加、评分表达式、精度、同分先到优先规则、top-10 哨兵不变；逐位核对 ID/分数及 Recall，检测无效/重复 ID。
- 小规模边界/同分/stream/context 正确性测试、全套 memcheck、缩小规模 racecheck/synccheck 必须先通过。正式监测同卡其他进程，发现竞争停止并保留原始结果。
- 其他 baseline 不重测、不增加搜索预算；保留历史曲线作参考。T2I 为历史结果。只输出 PNG，两图：原版/最终两条曲线、五方法汇总；旧图不覆盖。

## 优化假设与代价

1. D128 场景将 query tile 一次性载入 shared memory，在全部候选块中复用；精简最后一次维度块 MMA 后的重复 barrier。LAION q32 的 shared 增加至 38 KiB/block，可能降低并发，因此收益需实测。
2. 将每块 16 候选的评分分散给 128 个线程；维持每 query 的候选遍历顺序和稳定 top-10 插入。额外 shared 写回与 barrier 可能抵消评分并行收益。

原版与前三轮实现完整保留。新增后端显式 opt-in，不修改生产默认。
